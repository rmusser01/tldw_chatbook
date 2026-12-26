"""Review restore names what Replace's safety copy cannot keep (TASK-34100.16.1.3).

Live (g161v5-rt/19-25), replacing a fresh keyring-off profile passed Review
with nothing to acknowledge, then stopped after its journal in
``recovery_required`` with ``credential_unreadable`` codes, and the profile
opened only in recovery mode. The child below is that user's condition: the
null keyring set the way ``PYTHON_KEYRING_BACKEND`` sets it, the shipped
``[tldw_api]`` binding in the config, and ``credentials._credential_store``
NOT patched (dev's replacement tests swap it for a store wrapping the null
keyring directly, which is why none of them met this path).
"""

import pytest

from Tests.Backup_Recovery.test_home_citation_retirement import _run

_SCENARIO = r'''
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path
from Tests import network_guard
network_guard.install()
os.environ['PYTHON_KEYRING_BACKEND'] = 'keyring.backends.null.Keyring'
import keyring
from keyring.backends.null import Keyring
keyring.set_keyring(Keyring())
from tldw_chatbook.Backup_Recovery import bootstrap, credentials
from tldw_chatbook.Backup_Recovery.control_records import admission_authority
from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService, credential_row_cause

KEYCHAIN = sys.argv[3] if len(sys.argv) > 3 else 'null'
if KEYCHAIN == 'secure':
    # A working keychain with nothing stored: an in-memory secure-shaped
    # backend, never the real one.
    from Tests.RuntimePolicy.test_server_credentials import FakeKeyring
    from tldw_chatbook.runtime_policy.server_credentials import KeyringServerCredentialStore
    store = KeyringServerCredentialStore(keyring_backend=FakeKeyring())
    credentials._credential_store = lambda: store
else:
    # The production store builder runs; nothing stands in for it.
    assert credentials._credential_store.__module__ == credentials.__name__

source = Path(os.environ['TLDW_CONFIG_PATH'])
data = Path(os.environ['XDG_DATA_HOME']) / 'fixture'
data.mkdir(mode=0o700)

def set_config(theme):
    source.write_text(
        '[general]\nusers_name="default_user"\ndefault_theme=' + json.dumps(theme)
        + '\n[paths]\ndata_dir=' + json.dumps(str(data))
        # The shipped default binding every fresh profile carries.
        + '\n[tldw_api]\nbase_url = "http://127.0.0.1:8000"\n')
    source.chmod(0o600)

set_config('textual-dark')
admission_authority(bootstrap.default_bootstrap_root())
prepare = """
import os
from pathlib import Path
from Tests import network_guard
network_guard.install()
from Tests.Backup_Recovery.test_capture_service import _populate_required_dependencies
from tldw_chatbook.Backup_Recovery.capture_service import preview_capture
selector = Path(os.environ['TLDW_CONFIG_PATH'])
_populate_required_dependencies(preview_capture((selector,), options={'allow_partial': True}))
assert not network_guard.blocked_attempts()
"""
prepared = subprocess.run([sys.executable, '-c', prepare], capture_output=True,
                          text=True, timeout=60)
assert prepared.returncode == 0, prepared.stderr[-4000:]

def succeeded(service, operation):
    result = service.wait(operation)
    assert result['state'] == 'succeeded', dict(result)
    return result

service = RecoveryService(Path.home() / 'recovery-control')

def journals():
    control = service.control_root
    return sorted(path.name for path in control.glob('operation-*')) if control.exists() else []

# Workspaces too: dev refuses a Replace that keeps that group in place
# (preserved_group_path_changed:workspaces, TASK-48535).
GROUPS = ('settings', 'workspaces')
if KEYCHAIN == 'secure':
    # A setting that names a password entry the keychain does not have.
    from tldw_chatbook.Backup_Recovery.profile_paths import user_data_dir
    from tldw_chatbook.MCP.server_target_store import ConfiguredServerTargetStore
    from tldw_chatbook.MCP.unified_control_models import ConfiguredServerTarget
    GROUPS += ('tools',)
    peer = 'https://peer.example'
    ConfiguredServerTargetStore(
        user_data_dir(tomllib.loads(source.read_text())) / 'mcp_server_targets.json'
    ).save_targets([ConfiguredServerTarget(
        server_id=peer, label='Peer', base_url=peer, auth_reference='keyring:api_key')])
options = {'data_groups': GROUPS}
destination = Path.home() / 'settings.tldw-backup.zip'
try:
    preview = service.preview_backup((source,), options=options)
    assert preview.complete, preview.issues
    succeeded(service, service.start_backup((source,), preview.scope_digest, destination,
                                            options=options, password=None))
    set_config('textual-light')
    inspection = service.start_inspection(destination, password=None)
    succeeded(service, inspection)
    profile = service.summary(inspection)['profile_ids'][0]

    def review(acknowledged=(), **changed):
        choices = dict(
            mode='replace', profile_bases={}, target_configs={profile: source},
            external_destinations={}, profile_names={},
            target=service.preview_backup((source,), options={}),
            data_groups=GROUPS, acknowledged_credential_issues=acknowledged)
        plan = service.preview_restore(inspection, **choices)
        assert service.replacement_capability(plan)[0], service.replacement_capability(plan)
        return service.review_restore_credentials(inspection, plan, **dict(choices, **changed))

    # Review r1 (TE-5): choices that re-plan differently are refused, and
    # nothing is kept for either plan.
    try:
        review(data_groups=None)
    except ValueError as refused:
        assert refused.args == ('target_changed',), refused.args
    else:
        raise AssertionError('a review for different choices was accepted')
    assert not service._credential_reviews, service._credential_reviews

    # Review r1 (F7): a stage that cannot be removed is not ignored. Review
    # says it could not check, instead of leaving copies behind silently.
    # Only this module's binding is swapped; shutil itself is untouched.
    import shutil, types
    from tldw_chatbook.Backup_Recovery import credential_review
    def failing(path, ignore_errors=False, **kwargs):
        shutil.rmtree(path)
        if not ignore_errors:
            raise PermissionError('synthetic stage removal failure')
    credential_review.shutil = types.SimpleNamespace(rmtree=failing)
    try:
        _, unchecked = review()
    finally:
        credential_review.shutil = shutil
    assert unchecked.unavailable == 'permission_denied' and not unchecked.rows, unchecked
    assert not service._credential_reviews, service._credential_reviews

    # Review r2 (cr2-N3): the pass copies every credential-bearing original,
    # so it checks the space first, as the safety copy does, and copies
    # nothing when it is short. Only the pass's own check is made to fail.
    from tldw_chatbook.Backup_Recovery import space, storage_admission
    actual_capacity = space.require_capacity
    actual_copy = storage_admission.copy_capture_file
    copies = []
    def short(requirements):
        if any(path.name.startswith('credential-review-') for path in requirements):
            raise ValueError('insufficient_space')
        return actual_capacity(requirements)
    def counted_copy(*args, **kwargs):
        copies.append(args[1])
        return actual_copy(*args, **kwargs)
    space.require_capacity = short
    storage_admission.copy_capture_file = counted_copy
    try:
        _, short_review = review()
    finally:
        space.require_capacity = actual_capacity
    assert short_review.unavailable == 'insufficient_space' and not short_review.rows, short_review
    assert copies == [], copies
    assert not service._credential_reviews, service._credential_reviews

    # Review r2 (cr2-N3): Review reuses its findings while the plan is
    # unchanged apart from the acknowledgements, which change nothing the
    # safety copy can keep. Each run of the pass is counted.
    passes = []
    actual_pass = credential_review.review_rollback_credentials
    def counted_pass(*args, **kwargs):
        passes.append(1)
        return actual_pass(*args, **kwargs)
    credential_review.review_rollback_credentials = counted_pass

    plan, found = review()
    assert len(passes) == 1 and copies, (passes, copies)
    copied = len(copies)
    codes = found.codes
    labels = {row.label for row in found.rows}
    generation = sum(label.startswith(('Image generation key: ', 'Video generation key: '))
                     for label in labels)
    if KEYCHAIN == 'secure':
        # Nothing stored, which proves there is nothing to keep. The slots of
        # the shipped binding and of generation are optional, so an empty one
        # is not a credential at all (TASK-48348). The entry the server target
        # names reads as missing. Review r2 (vr2-N1): it is not listed and
        # needs no tick; the safety copy still reports it, so the plan Review
        # returns acknowledges it itself.
        prefix = 'credential_missing'
        assert codes == () and not labels, labels
        assert len(found.settled) == 1, found
        assert all(code.startswith(prefix + ':') for code in found.settled)
        assert set(found.settled) <= set(plan.acknowledged_credential_issues)
    else:
        # Every credential the safety copy cannot keep is named before Confirm.
        for purpose in ('API key', 'bearer token', 'access token', 'refresh token'):
            assert 'Server ' + purpose + ' for http://127.0.0.1:8000 (Profile settings)' in labels, labels
        # Unavailable: an optional slot may still hold a key the keychain this
        # process cannot use would show, so every one is reported.
        prefix = 'credential_keychain_unavailable'
        # Workspaces brings the chats along, so their citation key is listed too.
        others = [row for row in found.rows
                  if not row.label.startswith('Citation provenance key (')]
        assert generation == 8 and len(others) == 12, labels
        assert 'No secure system keychain' in credential_row_cause(prefix)
        assert all(code.startswith(prefix + ':') for code in codes), codes
        assert all(row.cause == credential_row_cause(prefix) for row in found.rows)
    # Review wrote nothing: no operation journal and no pending fence.
    assert journals() == [], journals()
    assert not bootstrap._records(bootstrap.default_bootstrap_root())[0]
    if codes:
        # Confirming the unacknowledged plan is refused before any journal exists.
        try:
            service.start_restore(inspection, plan, rollback_password=b'review-safety')
        except ValueError as refused:
            assert refused.args == ('rollback_credential_review_required',), refused.args
        else:
            raise AssertionError('an unacknowledged reviewed omission started a replacement')
        assert journals() == [], journals()

    # Review r1 (F2): an acknowledgement Review no longer lists (ticks kept
    # from an earlier Review whose list changed) is refused here too, before
    # any journal, so the user confirms the current list.
    stale, _ = review(codes + (prefix + ':' + '0' * 64,))
    try:
        service.start_restore(inspection, stale, rollback_password=b'review-safety')
    except ValueError as refused:
        assert refused.args == ('rollback_credential_review_changed',), refused.args
    else:
        raise AssertionError('a stale acknowledgement started a replacement')
    assert journals() == [], journals()

    plan, again = review(codes)
    assert set(again.codes) == set(codes)
    assert set(plan.acknowledged_credential_issues) == set(again.found)
    # Two more Reviews with only the acknowledgements changed: no new pass,
    # no new copy.
    assert len(passes) == 1 and len(copies) == copied, (passes, len(copies), copied)
    # A changed plan (the target config's content changed) runs it again.
    set_config('nord')
    plan, changed = review(codes)
    assert len(passes) == 2 and len(copies) > copied, (passes, len(copies), copied)
    assert set(changed.codes) == set(codes)
    assert set(plan.acknowledged_credential_issues) == set(changed.found)
    credential_review.review_rollback_credentials = actual_pass
    storage_admission.copy_capture_file = actual_copy
    result = succeeded(service, service.start_restore(inspection, plan,
                                                       rollback_password=b'review-safety'))
    assert result['result']['restoration_validated'] is True
    assert tomllib.loads(source.read_text())['general']['default_theme'] == 'textual-dark'
    assert not bootstrap._records(bootstrap.default_bootstrap_root())[0]
finally:
    service.close()
print('retired and reopened')
'''


@pytest.mark.parametrize("keychain", ["null", "secure"])
def test_review_names_safety_copy_omissions_and_acknowledged_replace_completes(
    tmp_path, keychain
):
    """Review lists the omissions with no journal; acknowledged Replace finishes.

    Before (base f566302143): no Review-time credential pass existed, and the
    same unacknowledged plan's Confirm stopped after its journal in
    ``recovery_required``: with ``credential_unreadable`` codes keyring-off,
    and with ``credential_missing`` codes on a working keychain holding none.
    Since review r2 (vr2-N1) the ``[secure]`` Review lists nothing: a keychain
    that answers "nothing stored" leaves the safety copy nothing to keep, so
    Review acknowledges the entry a setting names itself and the Replace completes with no tick.
    """
    _run(
        tmp_path,
        "review-credentials",
        "success",
        script=_SCENARIO.replace("sys.argv[3] if len(sys.argv) > 3 else 'null'", repr(keychain)),
        timeout=240,
    )


# A keychain change between Review and Confirm. The scenario above up to its
# first check, then its own steps: Review, Confirm (the safety copy finds
# something else and stops after its journal), abort, Review again.
_KEYCHAIN_CHANGED = _SCENARIO.split("    # Review r1 (TE-5)")[0] + r"""
    from tldw_chatbook.Backup_Recovery import replacement
    from tldw_chatbook.runtime_policy.server_credentials import (
        CredentialStoreUnavailable, ServerCredentialScope)
    # The shipped binding's API key, which the config names only implicitly.
    implicit = ServerCredentialScope(str(source), 'http://127.0.0.1:8000', 'api_key')
    store.set_scoped_secret(implicit, 'implicit-secret')
    working = credentials._credential_store
    def none():
        raise CredentialStoreUnavailable('synthetic')
    before, after = (none, working) if DIRECTION == 'gained' else (working, none)
    kinds = lambda found: {code.split(':', 1)[0] for code in found.codes}
    manual = 'credential_manual_recovery_required'
    unavailable = 'credential_keychain_unavailable'
    expected = [{unavailable}, {manual}]
    if DIRECTION == 'lost':
        expected.reverse()

    credentials._credential_store = before
    _, first = review()
    assert kinds(first) == expected[0], first
    plan, _ = review(first.codes)
    source_before = source.read_bytes()
    credentials._credential_store = after
    stopped = service.wait(service.start_restore(inspection, plan,
                                                 rollback_password=b'review-safety'))
    assert stopped['state'] == 'recovery_required', dict(stopped)
    assert expected[1] <= {code.split(':', 1)[0] for code in stopped['review_issues']}, dict(stopped)
    # Told to abort, the user reviews again in the same session.
    aborted = succeeded(service, service.start_recovery(
        stopped['result']['journal_operation_id'], action='abort'))
    assert aborted['result']['aborted'] and source.read_bytes() == source_before
    _, second = review()
    assert kinds(second) == expected[1], second

    # Its list is what the safety copy finds now, so the Replace finishes.
    plan, _ = review(second.codes)
    captured = []
    actual = replacement.process_credentials
    def recorded(*args, **kwargs):
        issues = actual(*args, **kwargs)
        captured.append(issues)
        return issues
    replacement.process_credentials = recorded
    succeeded(service, service.start_restore(inspection, plan,
                                             rollback_password=b'review-safety'))
    assert [set(issues) for issues in captured] == [set(second.found)], captured
    assert store.get_scoped_secret(implicit) == 'implicit-secret'
finally:
    service.close()
print('retired and reopened')
"""


@pytest.mark.parametrize("direction", ["gained", "lost"])
def test_review_after_an_abort_reads_the_changed_keychain(tmp_path, direction):
    """Findings the safety copy disproved are dropped, not listed again.

    Before: the plan is unchanged by the aborted Replace, so Review reused the
    findings from before the keychain changed, and every later Confirm stopped
    after its journal in the same way until Chatbook was restarted.
    """
    _run(
        tmp_path,
        "review-keychain-changed",
        "success",
        script=_KEYCHAIN_CHANGED.replace(
            "sys.argv[3] if len(sys.argv) > 3 else 'null'",
            f"'secure'; DIRECTION = {direction!r}",
        ),
        timeout=240,
    )
