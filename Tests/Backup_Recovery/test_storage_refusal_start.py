"""A refused subscriptions or scheduled-tasks database no longer stops the start (TASK-47540).

Each case builds a REAL isolated restore, writes the database path as an older
build could have saved it, and starts ``TldwCli`` headless in fresh processes.
"""

import pytest

from Tests.Backup_Recovery.test_home_citation_retirement import _run
from Tests.Backup_Recovery.test_recovery_service import _SERVICE_ISOLATED

# Fresh process: bind to the profile, then either build the bare database (the
# negative control) or start the whole app to UI ready and report what it sees.
_PROBE = r"""
import asyncio,json,sys
from pathlib import Path
from tldw_chatbook.cli import main_cli_runner
profile,control,key,mode=sys.argv[1:]
sys.argv=['tldw-chatbook','--recovery-profile',profile,'--recovery-control-root',control,'--help']
try:main_cli_runner()
except SystemExit as error:assert error.code in (0,None)
from tldw_chatbook import config
if mode=='control':
 try:
  if key=='subscriptions_db_path':
   from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
   SubscriptionsDB(config.get_subscriptions_db_path(),'probe')
  else:
   from tldw_chatbook.Scheduling.db.scheduled_tasks_db import ScheduledTasksDB
   ScheduledTasksDB(config.get_scheduled_tasks_db_path())
 except Exception as error:
  from tldw_chatbook.Utils.storage_unavailable import storage_refusal_reason
  print('REFUSED',storage_refusal_reason(error))
 else:print('OPENED')
 raise SystemExit(0)
from tldw_chatbook.app import TldwCli
async def main():
 app=TldwCli()
 told=[];original=app.notify
 def spy(message,*args,**kwargs):
  told.append((str(message),kwargs.get('severity'),kwargs.get('markup')));return original(message,*args,**kwargs)
 app.notify=spy
 report={}
 async with app.run_test(size=(150,48)) as pilot:
  async with asyncio.timeout(120):
   while not app._ui_ready:await asyncio.sleep(.05)
  async with asyncio.timeout(120):
   while app._boot_worker_gate is None or not app._boot_worker_gate.is_drained:await asyncio.sleep(.05)
  await asyncio.sleep(1)
  # Another feature still works: notes live in a different database.
  report['note_saved']=bool(app.chachanotes_db.add_note('still works','body'))
  report['subscriptions_db']=app.subscriptions_db is not None
  report['watchlists']=app.local_watchlists_service is not None
  report['scheduling']=app.scheduling_service is not None
  report['loop']=app.scheduler_loop is not None
  report['reasons']=[getattr(app,'watchlists_storage_unavailable_reason',None),getattr(app,'schedules_storage_unavailable_reason',None)]
  report['told']=told
  command=app.watchlists_command_service
  report['command']=command is not None
  if command is not None:
   import json as _j
   report['cadence']=_j.loads(command.set_briefing_schedule({'collection_id':'local:watchlist:1','cadence':'every_24_hours'}))
  from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
  route='watchlists_collections' if key=='subscriptions_db_path' else 'schedules'
  while type(app.screen).__name__=='FirstRunSetupWizard':await app.pop_screen()  # a fresh profile's wizard
  await app.handle_screen_navigation(NavigateToScreen(route))
  module='watchlists_collections_screen' if key=='subscriptions_db_path' else 'schedules_workbench'
  try:
   async with asyncio.timeout(60):
    while not type(app.screen).__module__.endswith(module):await asyncio.sleep(.1)
  except TimeoutError:pass
  report['stack']=[type(x).__module__+'.'+type(x).__name__ for x in app.screen_stack]
  report['screen']=type(app.screen).__name__
  await pilot.pause(2)
  shown=[]
  for widget in app.screen.query('Static'):
   shown.append(str(getattr(widget,'renderable',None) or getattr(widget,'content','')))
  report['surface']=' '.join(shown)
 print('REPORT '+json.dumps(report))
asyncio.run(main())
"""

_CHILD = r"""
import subprocess,sys
from pathlib import Path
from tldw_chatbook.cli import main_cli_runner
profile,control,key,refusal=sys.argv[1:]
sys.argv=['tldw-chatbook','--recovery-profile',profile,'--recovery-control-root',control,'--help']
try:main_cli_runner()
except SystemExit as error:assert error.code in (0,None)
from tldw_chatbook import config
from tldw_chatbook.Backup_Recovery import config_binding
user=config.get_user_data_dir()
if refusal=='valid':
 folder=user/'chosen';folder.mkdir(mode=0o700);value=str(folder/'chosen.db')
elif refusal=='outside':value=str(Path.home()/'outside.db')
else:value=str(user/'no_such_folder'/'chosen.db')
# An older build saved this value; the writer's own refusal is patched out.
keep=config_binding._refuse_moved_storage
config_binding._refuse_moved_storage=lambda *a:None
assert config.save_setting_to_cli_config('database',key,value),'older build did not save'
config_binding._refuse_moved_storage=keep
def fresh(mode):
 out=subprocess.run([sys.executable,'-c',PROBE,profile,str(control),key,mode],capture_output=True,text=True,timeout=300)
 assert out.returncode==0,out.stderr[-6000:]+out.stdout[-2000:]
 return out.stdout
control_out=fresh('control')
wanted={'outside':'REFUSED storage_scope_not_enrolled','missing':'REFUSED unsafe_parent:missing_','valid':'OPENED'}[refusal]
assert wanted in control_out,(refusal,control_out)
app_out=fresh('app')
line=[l for l in app_out.splitlines() if l.startswith('REPORT ')][-1]
import json
report=json.loads(line[7:])
feature='Watchlists' if key=='subscriptions_db_path' else 'Schedules'
mine=0 if key=='subscriptions_db_path' else 1
other=1-mine
assert report['note_saved'],report
told=[t for t in report['told'] if feature+' is unavailable' in t[0]]
if refusal=='valid':
 assert report['reasons']==[None,None],report
 assert report['watchlists'] and report['scheduling'] and report['loop'] and not told,report
 # No watchlist 1 exists, so a working store may answer not_found or its own storage error;
 # the pin is that the answer is not the Schedules-unavailable refusal.
 assert 'Schedules is unavailable' not in report['cadence'].get('message',''),report['cadence']
else:
 assert report['reasons'][mine] and not report['reasons'][other],report
 assert report['reasons'][mine].startswith({'outside':'storage_scope_not_enrolled','missing':'unsafe_parent'}[refusal]),report
 if mine==0:
  assert not report['subscriptions_db'] and not report['watchlists'],report   # no silent fallback
  assert report['scheduling'] and report['loop'],report                       # schedules still run
  assert not report['command'],report
 else:
  assert not report['scheduling'] and not report['loop'],report
  assert report['watchlists'] and report['command'],report   # watchlists commands stay
  assert report['cadence']['status']=='feature_unavailable' and 'Schedules is unavailable' in report['cadence']['message'],report
 assert len(told)==1 and told[0][1]=='warning' and told[0][2] is False,report['told']
 text=told[0][0]
 assert ('Settings > Expert > Advanced Config' in text and key in text and 'restart' in text),text
 if refusal=='missing':assert str(user/'no_such_folder') in text and 'create that folder' in text,text
 else:assert 'outside the folders' in text,text
 assert feature+' is unavailable' in report['surface'] and key in report['surface'],(report['surface'][-1500:],report['stack'])
print('storage refusal verified',key,refusal)
"""


@pytest.mark.parametrize("refusal", ("outside", "missing", "valid"))
@pytest.mark.parametrize("key", ("subscriptions_db_path", "scheduled_tasks_db_path"))
def test_refused_database_storage_leaves_the_app_running(tmp_path, key, refusal):
    launch = (
        "\n import subprocess\n"
        " child=subprocess.run([sys.executable,'-c',CHILD,profile,str(control),sys.argv[1],sys.argv[2]],capture_output=True,text=True,timeout=900)\n"
        " assert child.returncode==0,child.stderr[-6000:]+child.stdout[-3000:]\n"
        " print(child.stdout)\n"
    )
    script = (
        "CHILD="
        + repr("PROBE=" + repr(_PROBE) + "\n" + _CHILD)
        + "\n"
        + _SERVICE_ISOLATED.replace(
            " assert service.profiles()[0]['status']=='restoration_validated'",
            " assert service.profiles()[0]['status']=='restoration_validated'" + launch,
        ).replace(
            "assert _launch_descriptor(profile,control).profile_id==profile\nassert archive.path",
            "assert archive.path",
        )
    )
    _run(tmp_path, key, refusal, script=script, timeout=300)
