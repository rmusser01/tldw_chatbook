"""Only the installed config writer may advance an unchanged recovery binding."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from Tests.Backup_Recovery.test_home_citation_retirement import _run
from Tests.Backup_Recovery.test_recovery_service import _SERVICE_ISOLATED

_CHILD = r"""
import hashlib,json,os,sys
from pathlib import Path
from tldw_chatbook.cli import main_cli_runner
profile,control,mode=sys.argv[1:]
control=Path(control)
sys.argv=['tldw-chatbook','--recovery-profile',profile,'--recovery-control-root',str(control),'--help']
try:main_cli_runner()
except SystemExit as error:assert error.code in (0,None)
from tldw_chatbook import config
from tldw_chatbook.Backup_Recovery import bootstrap,storage_admission as storage
from tldw_chatbook.Backup_Recovery.isolated_restore import _launch_descriptor,profile_requirements
selected=config.get_cli_config_path();root=bootstrap.default_bootstrap_root()
name='profile-'+bootstrap._key(str(selected))+'.json'
record_path=root/name
association=root/('activation-'+bootstrap._key(str(selected))+'.json')
before=json.loads(record_path.read_bytes());activation_before=association.read_bytes()
requirements_before=profile_requirements(profile,control)
config_before=selected.read_bytes()
original=config.atomic_private_write_text
if mode in ('access_time','access_time_cleanup'):
 from tldw_chatbook.Backup_Recovery import config_binding
 native_stat=config_binding.os.stat
 native_replace=config_binding.os.replace
 accesses=0;publication_rejected=False
 def accessed_stat(path,*args,**kwargs):
  global accesses
  info=native_stat(path,*args,**kwargs)
  if Path(path).name not in (selected.name,name,association.name) and not Path(path).name.startswith('config-binding-'):
   return info
  accesses+=1
  fields={key:getattr(info,key) for key in dir(info) if key.startswith('st_')}
  fields['st_atime_ns']+=accesses*1000000000
  rows=list(info);rows[7]+=accesses
  return os.stat_result(rows,fields)
 def rejected_replace(source,*args,**kwargs):
  global publication_rejected
  if Path(source).name.startswith('config-binding-'):
   publication_rejected=True
   raise PermissionError('synthetic binding publication failure')
  return native_replace(source,*args,**kwargs)
 config_binding.os.stat=accessed_stat
 # This observer delegates the native dir_fd/follow_symlinks behavior unchanged.
 for capability in ('supports_dir_fd','supports_follow_symlinks'):
  supported=getattr(config_binding.os,capability)
  if native_stat in supported:setattr(config_binding.os,capability,supported|{accessed_stat})
 if mode=='access_time_cleanup':config_binding.os.replace=rejected_replace
def injected(*args,**kwargs):
 if mode=='failed_write':raise OSError('synthetic write failure')
 result=original(*args,**kwargs)
 if mode=='interrupted':raise InterruptedError('synthetic interruption after publication')
 if mode in ('published_inode_swap','authority_inode_swap'):
  target=selected if mode=='published_inode_swap' else record_path
  other=target.with_name('synthetic-replacement')
  other.write_bytes(target.read_bytes());other.chmod(0o600)
  os.replace(other,target)
 if mode=='generation_race':
  changed=dict(before);changed['activation']=dict(before['activation'],generation='foreign-generation')
  record_path.write_text(json.dumps(changed))
 return result
if mode in ('failed_write','interrupted','published_inode_swap','authority_inode_swap','generation_race'):
 config.atomic_private_write_text=injected
if mode=='external_preimage':
 selected.write_bytes(config_before+b'\n# external edit\n')
if mode=='provider':
 result=config.save_setting_to_cli_config('api_settings.openai','api_key','synthetic-reconnect-value')
elif mode in STORAGE_MODES:
 # TASK-47119: a [database] path a start would refuse is refused unwritten.
 import subprocess
 from loguru import logger
 from tldw_chatbook.Backup_Recovery import config_binding
 errors=[];logger.add(lambda message:errors.append(message.record['message']),level='ERROR')
 user=config.get_user_data_dir();outside=Path.home()/'outside.db'
 backup=config._advanced_backup_path(selected);backup.write_text('# earlier backup\n');backup.chmod(0o600)
 def start(*checks):
  return subprocess.run([sys.executable,'-c',START,profile,str(control),*checks],capture_output=True,text=True,timeout=120)
 key='media_db_path' if mode in ('outside_path','inside_path','relative_path') else 'subscriptions_db_path'
 value=str(outside)
 reason={'relative_path':'relative','not_a_path':'not_a_path'}.get(mode,'outside')
 if mode=='alias_outside':
  # Inside the user folder as spelled; the link leads outside, as admission resolves it.
  (Path.home()/'elsewhere').mkdir(mode=0o700);(user/'link').symlink_to(Path.home()/'elsewhere')
  value=str(user/'link'/'subscriptions.db')
 if mode=='relative_path':
  # Inside from this working directory; a start from another one is not.
  os.chdir(user);value='media.db'
 if mode=='not_a_path':
  # A start reads str(5), a path relative to the folder it starts from.
  value=5
 if mode in ('relative_to_absolute','way_back'):
  # An older build saved the value below (relative, or outside) and the binding followed.
  check=getattr(config_binding,'_refuse_moved_storage',None)
  if check:config_binding._refuse_moved_storage=lambda *args:None
  if mode=='relative_to_absolute':os.chdir(user);value='rel_sub.db'
  assert config.save_setting_to_cli_config('database',key,value),'the older build did not save'
  if check:config_binding._refuse_moved_storage=check
  before=json.loads(record_path.read_bytes());config_before=selected.read_bytes()
 if mode=='relative_to_absolute':
  # The same file from this working folder, spelled absolute: it is outside.
  os.chdir(Path.home());value=str(Path.home()/'rel_sub.db')
 if mode=='inside_path':
  # Outside the user folder but inside the binding (the isolated destinations).
  shared=user.parent.parent/'shared';shared.mkdir(mode=0o700);value=str(shared/'media.db')
 if mode=='way_back':
  # The start then stops (TASK-47540), which the fresh process below must see.
  broken=start('app')
  assert broken.returncode!=0 and 'storage_scope_not_enrolled' in broken.stderr,(broken.returncode,broken.stderr[-3000:])
  before=json.loads(record_path.read_bytes())
  # The unchanged outside value does not block an unrelated write.
  assert config.save_setting_to_cli_config('general','default_theme','textual-light'),'unrelated write was refused'
  before=json.loads(record_path.read_bytes())
  config_before=selected.read_bytes()
  value=str(user/'tldw_chatbook_subscriptions.db')
 if mode=='outside_subscriptions':
  # A refusal nobody took is never read as a later write's: an unrelated
  # write that fails inside the binding writer leaves none.
  assert not config.save_setting_to_cli_config('database',key,value),'refused write claimed success'
  def failing(*args,**kwargs):raise OSError('synthetic write failure')
  config.atomic_private_write_text=failing
  assert not config.save_setting_to_cli_config('general','default_theme','textual-light'),'failed write claimed success'
  config.atomic_private_write_text=original
  assert config_binding.take_storage_path_refusal() is None,'a stale refusal was read as a later write\'s'
 result=config.save_setting_to_cli_config('database',key,value)
 if mode in REFUSED_STORAGE:
  assert not result,'refused write claimed success'
  refusal=config_binding.take_storage_path_refusal()
 if mode=='outside_path':
  # Settings > Storage's writer refuses it too.
  from tldw_chatbook.UI.Settings_Modules.settings_config_adapter import SettingsConfigAdapter
  assert not SettingsConfigAdapter().save_sections({'database':{key:value}}),'Storage save claimed success'
  assert isinstance(config_binding.take_storage_path_refusal(),config.ConfigStoragePathBoundError)
 if mode in ('outside_path','not_a_path'):
  # So does the Advanced raw editor.
  import tomllib
  snapshot=config.read_cli_config_snapshot();edited=tomllib.loads(snapshot.serialized)
  edited.setdefault('database',{})[key]=value
  try:config.replace_cli_config_snapshot(config.dumps_cli_config(edited),snapshot)
  except config.ConfigStoragePathBoundError as error:assert error.settings==(key,) and error.reasons=={key:reason} and error.folder==user,error
  else:raise AssertionError('raw editor saved')
elif mode.startswith('isolated_'):
 # TASK-47104 round 5: the restore bound its destinations' parent, which
 # admits each new folder, but a start may still refuse it (absent parent,
 # an existing folder open to others), so any folder change is refused.
 from loguru import logger
 errors=[];logger.add(lambda message:errors.append(message.record['message']),level='ERROR')
 folder=config.get_user_data_dir();other=folder.parent/'alice'
 backup=config._advanced_backup_path(selected);backup.write_text('# earlier backup\n');backup.chmod(0o600)
 if mode=='isolated_existing_name':other.mkdir();other.chmod(0o755)
 if mode=='isolated_new_base':
  result=config.save_setting_to_cli_config('paths','data_dir',str(folder.parent.parent/'newbase'))
 else:
  result=config.save_setting_to_cli_config('general','users_name','alice')
else:
 result=config.save_setting_to_cli_config('general','default_theme','textual-light')
after=json.loads(record_path.read_bytes())
if mode.startswith('isolated_'):
 assert not result,'refused write claimed success'
 assert any('error_type=DataFolderBound' in line for line in errors),errors
 assert selected.read_bytes()==config_before,'refused write changed the config'
 assert after==before,'refused write advanced the binding'
 assert backup.read_text()=='# earlier backup\n','refused write replaced the backup'
 assert not (folder.parent.parent/'newbase').exists()
 assert other.is_dir()==(mode=='isolated_existing_name')
 import subprocess
 start=subprocess.run([sys.executable,'-c',START,profile,str(control)],capture_output=True,text=True,timeout=120)
 assert start.returncode==0,start.stderr[-6000:]
 assert 'STARTED '+str(folder) in start.stdout,start.stdout[-2000:]
elif mode in REFUSED_STORAGE:
 assert any('phase=before_replace' in line and 'error_type=StoragePathBound' in line for line in errors),errors
 assert isinstance(refusal,config.ConfigStoragePathBoundError),refusal
 assert refusal.settings==(key,) and refusal.reasons=={key:reason} and refusal.folder==user,(refusal.settings,refusal.reasons,refusal.folder)
 from tldw_chatbook.UI.Settings_Modules.settings_advanced_config import storage_path_bound_copy
 copy=storage_path_bound_copy(refusal,lambda name:'[database] '+name)
 said={'outside':'This save would put [database] '+key+' outside them.','relative':'This save would give [database] '+key+' a relative path, which depends on the folder the app is started from.','not_a_path':'This save would set [database] '+key+' to a value that is not a path.'}
 assert said[reason] in copy and not any(text in copy for other,text in said.items() if other!=reason),copy
 assert "Choose an absolute path in a folder that already exists inside this profile's folder ("+str(user)+")" in copy,copy
 assert selected.read_bytes()==config_before,'refused write changed the config'
 assert after==before,'refused write advanced the binding'
 assert backup.read_text()=='# earlier backup\n','refused write replaced the backup'
 started=start('get_'+key)
 assert started.returncode==0,started.stderr[-6000:]
 # The stored relative path: an isolated profile starts in its config folder.
 kept=selected.parent/'rel_sub.db' if mode=='relative_to_absolute' else user
 assert 'ADMITTED get_'+key+' '+str(kept) in started.stdout,started.stdout[-2000:]
elif mode in ('theme','provider','access_time','inside_path','way_back'):
 assert result,'installed settings write did not succeed'
 assert after==dict(before,fingerprint=hashlib.sha256(selected.read_bytes()).hexdigest()),'binding did not follow successful owned write'
 assert after['fingerprint']!=before['fingerprint']
 assert association.read_bytes()==activation_before
 assert profile_requirements(profile,control)==requirements_before
 assert _launch_descriptor(profile,control).profile_id==profile
 if mode=='inside_path':
  # An unrelated write on a profile whose database is outside its user folder.
  assert config.save_setting_to_cli_config('general','default_theme','textual-light'),'unrelated write was refused'
  assert json.loads(record_path.read_bytes())['fingerprint']==hashlib.sha256(selected.read_bytes()).hexdigest()
 if mode in ('inside_path','way_back'):
  # A fresh process starts the profile and opens the saved path.
  started=start('get_'+key,*(('app',) if mode=='way_back' else ()))
  assert started.returncode==0,started.stderr[-6000:]
  assert 'ADMITTED get_'+key+' '+value in started.stdout,started.stdout[-2000:]
  assert mode!='way_back' or 'CONSTRUCTED' in started.stdout,started.stdout[-2000:]
else:
 assert after['fingerprint']==before['fingerprint'],'unverified mutation refreshed binding'
 if mode!='external_preimage':assert not result,'failed/racing write claimed full success'
 if mode=='failed_write':assert selected.read_bytes()==config_before
 else:
  try:_launch_descriptor(profile,control)
  except (ValueError,OSError):pass
  else:raise AssertionError('unverified changed config remained launchable')
if mode in ('access_time','access_time_cleanup'):
 assert not list((root/'admission').glob('config-binding-*.json')),'verified temporary binding was not cleaned up'
 if mode=='access_time_cleanup':
  assert publication_rejected,'write failed before the intended publication error'
  assert selected.read_bytes()!=config_before,'config owner did not publish its write'
print('verified config binding outcome',mode)
"""

# A fresh start on the isolated profile; prints the user data folder it opens,
# then admits each named config getter's path or ('app') builds the app.
_START = r"""
import sys
from tldw_chatbook.cli import main_cli_runner
profile,control,*checks=sys.argv[1:]
sys.argv=['tldw-chatbook','--recovery-profile',profile,'--recovery-control-root',control,'--help']
try:main_cli_runner()
except SystemExit as error:assert error.code in (0,None)
from tldw_chatbook import config
print('STARTED',config.get_user_data_dir())
for check in checks:
 if check=='app':
  # The app's constructor: a refused subscriptions database stops it (TASK-47540).
  from tldw_chatbook.app import TldwCli
  TldwCli();print('CONSTRUCTED')
 else:
  from tldw_chatbook.Backup_Recovery.storage_admission import acquire_storage
  path=getattr(config,check)();acquire_storage(path).close();print('ADMITTED',check,path)
"""


# TASK-47119: refused unwritten by every writer, the first six: a database
# path outside the binding, one through a link that resolves outside, a new
# relative one, a value that is not a path, and a stored relative path
# respelled absolute from a folder outside. One inside it, and the way back
# from an outside one an older build saved, save and start.
_STORAGE_MODES = (
    "outside_path",
    "outside_subscriptions",
    "alias_outside",
    "relative_path",
    "not_a_path",
    "relative_to_absolute",
    "inside_path",
    "way_back",
)


@pytest.mark.parametrize(
    "mode",
    (
        "theme",
        "provider",
        *_STORAGE_MODES,
        "external_preimage",
        "published_inode_swap",
        "authority_inode_swap",
        "generation_race",
        "failed_write",
        "interrupted",
        "access_time",
        "access_time_cleanup",
        # TASK-47104 round 5 (review probes b, c): refused unwritten.
        "isolated_rename",
        "isolated_new_base",
        "isolated_existing_name",
    ),
)
def test_owned_config_write_preserves_only_verified_binding(tmp_path, mode):
    launch = r"""
 import subprocess
 child=subprocess.run([sys.executable,'-c',CHILD,profile,str(control),sys.argv[2]],capture_output=True,text=True,timeout=150)
 assert child.returncode==0,child.stderr[-6000:]+child.stdout[-1000:]
 print(child.stdout)
"""
    script = (
        "CHILD="
        + repr(
            "START="
            + repr(_START)
            + "\nSTORAGE_MODES="
            + repr(_STORAGE_MODES)
            + "\nREFUSED_STORAGE="
            + repr(_STORAGE_MODES[:6])
            + "\n"
            + _CHILD
        )
        + "\n"
        + _SERVICE_ISOLATED.replace(
            " assert service.profiles()[0]['status']=='restoration_validated'",
            " assert service.profiles()[0]['status']=='restoration_validated'" + launch,
        ).replace(
            "assert _launch_descriptor(profile,control).profile_id==profile\nassert archive.path",
            "assert archive.path",
        )
    )
    _run(tmp_path, "isolated", mode, script=script, timeout=50)


@pytest.mark.parametrize(
    ("stored", "proposed", "refused"),
    (
        # A start reads str(value): nan stays nan, so an unrelated write saves.
        ("nan", "nan", False),
        # 1, true and 1.0 are three different relative files to a start.
        ("1", "true", True),
        ("true", "1.0", True),
    ),
)
def test_a_value_that_is_not_a_path_compares_as_a_start_reads_it(
    stored, proposed, refused
):
    from tldw_chatbook.Backup_Recovery import config_binding
    from tldw_chatbook.Backup_Recovery.profile_paths import StoragePathBound

    def text(value, theme):
        return (
            f"[general]\ndefault_theme = {theme!r}\n"
            f"[database]\nsubscriptions_db_path = {value}\n"
        )

    current, changed = text(stored, "a"), text(proposed, "b")
    # Not a path: refused before any scope is needed, so no binding is read.
    if not refused:
        config_binding._refuse_moved_storage(None, None, current, changed)
        return
    with pytest.raises(StoragePathBound) as error:
        config_binding._refuse_moved_storage(None, None, current, changed)
    assert error.value.reasons == {"subscriptions_db_path": "not_a_path"}


@pytest.mark.parametrize("explicit_selector", [False, True])
def test_default_binding_survives_owned_config_write_before_first_activation(
    tmp_path, explicit_selector
):
    from Tests.Backup_Recovery.test_bound_config_companions import _SCRIPT

    script = _SCRIPT.replace(
        "print('retired and reopened')",
        "registry_before=bootstrap._registry(root)\n"
        "assert before[0].get('activation') is None\n"
        "assert config.save_setting_to_cli_config('general','default_theme','textual-light')\n"
        "after=bootstrap._records(root)[1]\n"
        "assert bootstrap._binding(selected,after,bootstrap._registry(root)) is not None,"
        "'ordinary installed write invalidated the default binding'\n"
        "assert after[0]['roots']==before[0]['roots']\n"
        "assert after[0]['namespaces']==before[0]['namespaces']\n"
        "assert after[0].get('activation') is None\n"
        "assert bootstrap._registry(root)==registry_before\n"
        "print('retired and reopened')",
    )
    if not explicit_selector:
        script = script.replace(
            "os.environ['TLDW_CONFIG_PATH']=str(selected)",
            "os.environ.pop('TLDW_CONFIG_PATH',None)",
        )
    _run(tmp_path, "default-binding", "owned-write", script=script, timeout=30)


def test_disjoint_profile_write_does_not_invalidate_owned_publication(tmp_path):
    from Tests.Backup_Recovery.test_bound_config_companions import _SCRIPT

    setup = r"""
other_parent=home/'other-profile';other_parent.mkdir(mode=0o700)
other=other_parent/'config.toml';other_data=home/'other-data'
other_data.mkdir(mode=0o700);(other_data/'other').mkdir(mode=0o700)
other.write_text(f'[general]\nusers_name="other"\n[paths]\ndata_dir="{other_data.as_posix()}"\n')
other.chmod(0o600);other.with_name(other.name+'.lock').touch(mode=0o600)
authority.register('other-profile',(other,other_data))
bind_profile(root,other,('other-profile',),root/'admission')
"""
    concurrent_write = r"""
import subprocess,sys
registry_before=bootstrap._registry(root)
original=config.atomic_private_write_text
child_code='from tldw_chatbook import config; assert config.save_setting_to_cli_config("general","default_theme","textual-light")'
def interleaved(*args,**kwargs):
 child_env=os.environ.copy();child_env['TLDW_CONFIG_PATH']=str(other)
 child=subprocess.run([sys.executable,'-c',child_code],env=child_env,capture_output=True,text=True,timeout=20)
 assert child.returncode==0,child.stderr[-2500:]
 return original(*args,**kwargs)
config.atomic_private_write_text=interleaved
assert config.save_setting_to_cli_config('general','default_theme','textual-dark')
rows=bootstrap._records(root)[1]
for selector in (selected,other):
 assert bootstrap._binding(selector,rows,bootstrap._registry(root)) is not None
assert bootstrap._registry(root)==registry_before
assert [(r['selector'],r['roots'],r['namespaces']) for r in rows]==[(r['selector'],r['roots'],r['namespaces']) for r in before]
print('retired and reopened')
"""
    script = _SCRIPT.replace(
        "before=bootstrap._records(root)[1]",
        setup + "\nbefore=bootstrap._records(root)[1]",
    ).replace("print('retired and reopened')", concurrent_write)
    _run(tmp_path, "disjoint-profile", "owned-write", script=script, timeout=40)


# TASK-47104: a Replace binds the user directory itself
# (replacement._first_user_data_root), so a config that selects another folder
# is refused at every later start. Each app writer must refuse it unwritten.
_REFUSED = (
    "editor_name",
    "editor_data_dir",
    "raw_name",
    "mapping_name",
    "setting_name",
    "setting_data_dir",
    "legacy_paths_data_dir",
    # Round 4: the raw name keeps the folder (default_user); the written text
    # does not (toml.dumps writes x1b), so the early check must see that text.
    "editor_escape",
    # Round 4: a relative data_dir selects the folder only from the writer's
    # working directory (here HOME); the start below runs from the repo root.
    "relative_data_dir",
    # Round 5 (review probes a, d, e): a bound root admits each new folder, and
    # round 4 let each commit. A start then refused a and d (absent parent; the
    # HOME lock with no data_dir) and accepted e, opening a new, empty
    # <user>/default_user: a silent remap.
    "editor_nested_data_dir",
    "setting_nested_data_dir",
    "base_root_name",
    "setting_user_data_dir",
    # Round 6 (N1): with both default roots present no folder resolves, so the
    # name keys it; this rename moves the folder once a root is removed.
    "ambiguous_name",
)
# Writes that keep the folder: they save, and a bound profile's binding follows.
# Round 6 (N1): ambiguous_theme keeps the name and data_dir under both roots;
# it commits, and only the refresh reports the two roots.
_SAVED = (
    "editor_control",
    "setting_control",
    "equiv_name",
    "equiv_data_dir",
    "ambiguous_theme",
)

_BOUND_FOLDER = r"""
from Tests.network_guard import install
install()
import hashlib,os,sys
from pathlib import Path
from tldw_chatbook.Backup_Recovery import bootstrap
from tldw_chatbook.Backup_Recovery.control_records import admission_authority,bind_profile
from tldw_chatbook.Backup_Recovery.profile_paths import default_base_data_dir
phase,mode,refused=sys.argv[1],sys.argv[2],sys.argv[3]=='refused'
selected=Path(os.environ['TLDW_CONFIG_PATH']);root=bootstrap.default_bootstrap_root()
user=default_base_data_dir()/'default_user';elsewhere=Path.home()/'elsewhere'
# The same folder spelled with '~' and a trailing '/'.
same_base='~/'+user.parent.relative_to(Path.home()).as_posix()+'/'
if phase=='write':
 user.parent.mkdir(parents=True,mode=0o700);user.mkdir(mode=0o700);(user/'kept.txt').write_text('restored')
 if mode!='unbound_name':
  # Review probe d: the binding's data root is the base data dir.
  bound=user.parent if mode=='base_root_name' else user
  authority=admission_authority(root);authority.register('restored',(selected,bound))
  bind_profile(root,selected,('restored',),root/'admission')
 from tldw_chatbook import config
 from loguru import logger
 errors=[];logger.add(lambda message:errors.append(message.record['message']),level='ERROR')
 assert config.get_user_data_dir()==user
 before=selected.read_bytes();records=bootstrap._records(root)[1]
 backup=config._advanced_backup_path(selected);backup.write_text('# earlier backup\n');backup.chmod(0o600)
 text=before.decode()
 if mode=='relative_data_dir':os.chdir(Path.home())
 # Both default roots (ADR-127): the fallback appears after the start chose.
 fallback=Path.home()/'.tldw_cli-data'
 if mode.startswith('ambiguous_'):fallback.mkdir(mode=0o700)
 try:
  if mode.startswith('editor_'):
   snapshot=config.read_cli_config_snapshot()
   edited={'editor_name':text.replace('default_user','alice'),
    'editor_escape':text.replace('default_user','default\\u001buser'),
    'editor_data_dir':text+'\n[paths]\ndata_dir = "'+elsewhere.as_posix()+'"\n',
    'editor_nested_data_dir':text+'\n[paths]\ndata_dir = "'+(user/'sub').as_posix()+'"\n',
    'editor_control':text+'\n[task_47104_control]\nkept = true\n'}[mode]
   config.replace_cli_config_snapshot(edited,snapshot);outcome='saved'
  elif mode=='raw_name':
   config.replace_cli_config_serialized(text.replace('default_user','alice'));outcome='saved'
  elif mode=='mapping_name':
   import tomllib
   data=tomllib.loads(text);data['general']['users_name']='alice'
   config.replace_cli_config(data);outcome='saved'
  else:
   section,key,value={'setting_name':('general','users_name','alice'),
    'setting_data_dir':('paths','data_dir',elsewhere.as_posix()),
    'legacy_paths_data_dir':('Paths','data_dir',elsewhere.as_posix()),
    'setting_control':('general','default_theme','textual-light'),
    'unbound_name':('general','users_name','alice'),
    'equiv_name':('general','users_name','default user'),
    'equiv_data_dir':('paths','data_dir',same_base),
    'relative_data_dir':('paths','data_dir',user.parent.relative_to(Path.home()).as_posix()),
    'setting_nested_data_dir':('paths','data_dir',(user/'sub').as_posix()),
    'setting_user_data_dir':('paths','data_dir',user.as_posix()),
    'base_root_name':('general','users_name','alice'),
    'ambiguous_name':('general','users_name','alice'),
    'ambiguous_theme':('general','default_theme','textual-light')}[mode]
   outcome='saved' if config.save_setting_to_cli_config(section,key,value) else 'not saved'
 except Exception as error:
  outcome=type(error).__name__
 print('OUTCOME',outcome)
 if mode.startswith('ambiguous_'):fallback.rmdir()
 after=bootstrap._records(root)[1]
 if refused:
  if mode.startswith('editor_') or mode in ('raw_name','mapping_name'):
   assert outcome=='DataFolderBound',outcome
  else:
   # The settings writers report False; the logged cause must be this refusal.
   assert outcome=='not saved',outcome
   assert any('phase=before_replace' in line and 'error_type=DataFolderBound' in line for line in errors),errors
  assert selected.read_bytes()==before,'refused write changed the config'
  assert after==records,'refused write changed the binding'
  assert backup.read_text()=='# earlier backup\n','refused write replaced the backup'
  assert not (user.parent/'alice').exists() and not elsewhere.exists()
  assert not (user/'sub').exists() and not (user/'default_user').exists()
 else:
  if mode=='ambiguous_theme':
   # The folder check passes, so the write commits and the binding follows;
   # the refresh then meets both roots, which a start refuses too (ADR-127).
   assert outcome=='not saved',outcome
   assert any('phase=cache_reload' in line and 'error_type=ValueError' in line for line in errors),errors
  else:assert outcome=='saved',outcome
  assert selected.read_bytes()!=before
  if mode=='unbound_name':
   assert after==records==[]
  else:
   assert after[0]['fingerprint']==hashlib.sha256(selected.read_bytes()).hexdigest()
else:
 from tldw_chatbook import config
 expected=user.parent/'alice' if mode=='unbound_name' else user
 assert config.get_user_data_dir()==expected,config.get_user_data_dir()
 assert (user/'kept.txt').read_text()=='restored'
print('verified',phase,mode)
"""


def _bound_folder_child(home: Path, phase: str, mode: str, outcome: str) -> None:
    from Tests.Backup_Recovery.restart_observation import _wait_while_busy

    env = dict(
        os.environ,
        HOME=str(home),
        USERPROFILE=str(home),
        XDG_CONFIG_HOME=str(home / "xdg-config"),
        XDG_DATA_HOME=str(home / "xdg-data"),
        TLDW_CONFIG_PATH=str(home / "selected-config" / "config.toml"),
        TLDW_TEST_MODE="1",
        TLDW_DISABLE_CONFIG_WATCH="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    log = home.parent / f"{phase}-output.log"
    with log.open("w", encoding="utf-8") as output:
        process = subprocess.Popen(
            [sys.executable, "-X", "utf8", "-c", _BOUND_FOLDER, phase, mode, outcome],
            cwd=Path(__file__).resolve().parents[2],
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
            text=True,
        )
        # TASK-41117: fail a hang (no CPU for 45 s), not a slow run on a loaded host.
        returncode = _wait_while_busy(process, idle=45, timeout=180)
    observed = log.read_text(encoding="utf-8", errors="replace")
    assert returncode == 0, observed[-8000:]
    assert f"verified {phase} {mode}" in observed


@pytest.mark.parametrize(
    ("mode", "outcome"),
    [*((mode, "refused") for mode in _REFUSED), *((mode, "saved") for mode in _SAVED)]
    + [("unbound_name", "saved")],
)
def test_bound_profile_data_folder_change_is_refused_unwritten(tmp_path, mode, outcome):
    """A bound user folder survives every app writer, and the next start opens it.

    Writes that keep the folder still save; an unbound profile may still rename.
    """
    home = tmp_path.resolve() / "home"
    (home / "selected-config").mkdir(parents=True, mode=0o700)
    home.chmod(0o700)
    config = home / "selected-config" / "config.toml"
    config.write_text('[general]\nusers_name="default_user"\n')
    config.chmod(0o600)
    _bound_folder_child(home, "write", mode, outcome)
    _bound_folder_child(home, "start", mode, outcome)
