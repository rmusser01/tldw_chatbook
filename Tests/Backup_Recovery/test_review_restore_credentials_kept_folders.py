"""Review's credential codes match the safety copy's over kept folders.

TASK-34100.16.1.3 review round r1 (F1). Review restore runs the safety copy's
credential pass on the originals a Replace will retire or overwrite. A target
folder at the same path as an archive folder stays in place (publication keeps
it as directory metadata), and the safety copy reads every file beneath it
with metadata relative to that folder. Review's first form left those kept
folders out, so the files beneath them had no metadata, and two branches of
the credential pass that depend on it disagreed with the safety copy:

- ``rag_profiles/custom_profiles.json`` (a legacy retrieval definition) read
  as an unsupported format, a code the safety copy never reports;
- a skills ``trust/`` file lost its manual-unlock disclosure, which the safety
  copy does report.

Either way the acknowledged set differed from the safety copy's, and Confirm
stopped after its journal in ``recovery_required``, the failure this task
fixes. The child is the user's condition (null keyring, the production
credential store builder, the shipped ``[tldw_api]`` binding) on a profile
that holds such a folder. Acknowledging exactly what Review lists must let the
replacement validate: the safety copy refuses any other omission it finds.
"""

import pytest

from Tests.Backup_Recovery.test_home_citation_retirement import _run

_SCENARIO = r'''
import asyncio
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
from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService

FOLDER = sys.argv[3] if len(sys.argv) > 3 else 'rag'
# The production store builder runs; nothing stands in for it.
assert credentials._credential_store.__module__ == credentials.__name__

source = Path(os.environ['TLDW_CONFIG_PATH'])
data = Path(os.environ['XDG_DATA_HOME']) / 'fixture'
data.mkdir(mode=0o700)

def set_config(theme):
    source.write_text(
        '[general]\nusers_name="default_user"\ndefault_theme=' + json.dumps(theme)
        + '\n[paths]\ndata_dir=' + json.dumps(str(data))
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
                          text=True, timeout=120)
assert prepared.returncode == 0, prepared.stderr[-4000:]

from tldw_chatbook.Backup_Recovery.profile_paths import user_data_dir
profile_data = user_data_dir(tomllib.loads(source.read_text()))
# Workspaces too: dev refuses a Replace that keeps that group in place
# (preserved_group_path_changed:workspaces, TASK-48535).
if FOLDER == 'rag':
    groups = ('settings', 'workspaces', 'retrieval')
    folder = profile_data / 'rag_profiles'
    folder.mkdir(mode=0o700, parents=True)
    (folder / 'custom_profiles.json').write_text('{"profiles": []}')
    (folder / 'custom_profiles.json').chmod(0o600)
else:
    groups = ('settings', 'workspaces', 'tools')
    from tldw_chatbook.Skills_Interop.local_skills_service import LocalSkillsService
    from tldw_chatbook.Skills_Interop.skill_trust_service import SkillTrustService
    from tldw_chatbook.Skills_Interop.skill_trust_store import (
        FileSkillTrustGenerationMarkerStore, SkillTrustStore)
    root = profile_data / 'skills'
    trust_root = root / 'trust'
    trust = SkillTrustService(
        skills_dir=root / 'skills',
        trust_store=SkillTrustStore(trust_root, FileSkillTrustGenerationMarkerStore(
            trust_root / 'generation_marker.json', store_dir=trust_root)))
    trust.unlock_with_passphrase('test-only-passphrase', salt=b'6' * 32)
    local = LocalSkillsService(store_dir=root, trust_service=trust)
    asyncio.run(local.create_skill(
        name='demo', content='---\nname: demo\ndescription: test\n---\n# Demo\n'))
    trust.bootstrap_trust()
    assert any(trust_root.rglob('*.json')), list(trust_root.rglob('*'))

def succeeded(service, operation):
    result = service.wait(operation)
    assert result['state'] == 'succeeded', dict(result)
    return result

service = RecoveryService(Path.home() / 'recovery-control')

def journals():
    control = service.control_root
    return sorted(path.name for path in control.glob('operation-*')) if control.exists() else []

options = {'data_groups': groups}
destination = Path.home() / 'kept.tldw-backup.zip'
try:
    preview = service.preview_backup((source,), options=options)
    assert preview.complete, preview.issues
    succeeded(service, service.start_backup((source,), preview.scope_digest, destination,
                                            options=options, password=None))
    set_config('textual-light')
    inspection = service.start_inspection(destination, password=None)
    succeeded(service, inspection)
    profile = service.summary(inspection)['profile_ids'][0]

    def review(acknowledged=()):
        choices = dict(
            mode='replace', profile_bases={}, target_configs={profile: source},
            external_destinations={}, profile_names={},
            target=service.preview_backup((source,), options={}),
            data_groups=groups, acknowledged_credential_issues=acknowledged)
        plan = service.preview_restore(inspection, **choices)
        assert service.replacement_capability(plan)[0], service.replacement_capability(plan)
        return service.review_restore_credentials(inspection, plan, **choices)

    plan, found = review()
    assert found.unavailable is None, found.unavailable
    codes = found.codes
    kinds = sorted({code.split(':', 1)[0] for code in codes})
    print('REVIEW_KINDS', kinds, len(codes), flush=True)
    # The kept folder's files carry the safety copy's metadata at Review too.
    assert not any(code.startswith('credential_rag_definition_format_unsupported:')
                   for code in codes), codes
    if FOLDER == 'skills':
        assert any(code.startswith('credential_skill_trust_manual_unlock_required:')
                   for code in codes), codes
    assert journals() == [], journals()

    plan, again = review(codes)
    assert set(again.codes) == set(codes)
    # What the safety copy itself finds, recorded as it checks. It accepts a
    # list with more on it than that, so finishing alone would not prove a match.
    from tldw_chatbook.Backup_Recovery import replacement
    captured = []
    actual = replacement.process_credentials
    def recorded(*args, **kwargs):
        issues = actual(*args, **kwargs)
        captured.append(issues)
        return issues
    replacement.process_credentials = recorded
    result = service.wait(service.start_restore(inspection, plan,
                                                 rollback_password=b'review-safety'))
    assert [set(issues) for issues in captured] == [set(again.found)], captured
    assert result['state'] == 'succeeded', (dict(result), kinds)
    assert result['result']['restoration_validated'] is True
    assert tomllib.loads(source.read_text())['general']['default_theme'] == 'textual-dark'
finally:
    service.close()
print('retired and reopened')
'''


@pytest.mark.parametrize("folder", ["rag", "skills"])
def test_review_codes_equal_the_safety_copy_over_a_kept_folder(tmp_path, folder):
    """Review finds what the safety copy finds, and the Replace validates.

    Before (branch 90b5824d51): ``rag`` Review listed
    ``credential_rag_definition_format_unsupported`` for the legacy
    definition, and the acknowledged Replace stopped after its journal in
    ``recovery_required``; ``skills`` Review missed the trust files'
    ``credential_skill_trust_manual_unlock_required``.
    """
    _run(
        tmp_path,
        "review-kept-folders",
        "success",
        script=_SCENARIO.replace("sys.argv[3] if len(sys.argv) > 3 else 'rag'", repr(folder)),
        timeout=240,
    )
