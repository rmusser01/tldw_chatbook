"""TASK-43700: a Backup the live app refuses to pause says why, at once.

The app's maintenance monitor refuses to pause for unsaved work or for a
speech model in use. Before this task the refusal was stored on the app and
never read: the capture waited out its 60 s admission deadline and the Backup
screen showed "could not pause background work in time", so the obvious retry
failed the same way. These child processes drive the real app, its real
Console composer and the real Backup screen and recovery service.
"""

import pytest

from Tests.Backup_Recovery.native_package import (
    native_package as native_package,  # noqa: PLC0414
)
from Tests.Backup_Recovery.test_home_citation_retirement import _run

_SCRIPT = r'''
import asyncio,os,sys,time
from pathlib import Path
from Tests.network_guard import install,blocked_attempts
install()
for name in ('sounddevice','pyaudio'):sys.modules[name]=None
import keyring
from keyring.backends.null import Keyring
keyring.set_keyring(Keyring())
selector=Path(os.environ['TLDW_CONFIG_PATH'])
# A send-ready Console provider keeps the setup modal off the composer.
selector.write_text('[general]\nusers_name="default_user"\ndefault_tab="chat"\n[first_run]\nsetup_completed=true\n[splash_screen]\nenabled=false\n'
 '[chat_defaults]\nprovider="llama_cpp"\nmodel="local-model"\n[api_settings.llama_cpp]\napi_url="http://127.0.0.1:9099"\nmodel="local-model"\n')
selector.chmod(0o600)
from textual.widgets import Button,Input,Static
from tldw_chatbook.app import TldwCli
from tldw_chatbook.Backup_Recovery import inventory,storage_admission as storage
from tldw_chatbook.Backup_Recovery.admission import Admission
from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen
from tldw_chatbook.UI.Screens.chat_screen import ChatScreen
from tldw_chatbook.Widgets.Console.console_composer_bar import ConsoleComposerBar
case=sys.argv[1]
TIMEOUT_COPY='could not pause background work in time'
# When each capture began waiting for the app to pause (its 60 s admission).
waits=[]
original_maintenance=Admission.maintenance
def timed_maintenance(self,namespaces,timeout,*,cancel=None):
 if timeout==60:waits.append(time.monotonic())
 return original_maintenance(self,namespaces,timeout,cancel=cancel)
Admission.maintenance=timed_maintenance
async def until(predicate,seconds=90):
 async with asyncio.timeout(seconds):
  while not predicate():await asyncio.sleep(.05)
def status(screen):return str(screen.query_one('#backup-status',Static).content)
def coverage(screen):return str(screen.query_one('#backup-coverage',Static).render())
def partial_cause(screen):
 """Why a review is Partial: the blocking items, the inventory issues, its first rows.

 The runner keeps only the end of the child's output, so the summary comes last.
 """
 preview=screen._preview
 blocking=[f'{item.owner}: {item.status}'+(f' — {item.path}' if item.path else '')
  for item in preview.items if item.status in inventory.BLOCKING or item.owner=='unknown']
 return blocking[:12],f'{len(blocking)} blocking',sorted(preview.issues),coverage(screen).splitlines()[:3]
async def press(pilot,screen,identifier):
 button=screen.query_one(identifier,Button)
 button.scroll_visible(animate=False);await pilot.pause()
 button.focus();await pilot.press('enter')
async def backup(app,pilot,name):
 """Review and Create on the real Backup screen; wait for the operation to end."""
 app.action_backup_restore()
 await until(lambda:isinstance(app.screen,BackupRestoreScreen) and app.screen.is_mounted and bool(app.screen.query('#backup-open-create')))
 screen=app.screen
 await pilot.pause()
 await press(pilot,screen,'#backup-open-create')
 screen.query_one('#backup-destination',Input).value=str(Path.home()/name)
 # Let the form edit clear any earlier review before this one starts.
 await pilot.pause();await until(lambda:screen._reviewed is None)
 await press(pilot,screen,'#backup-review')
 create=screen.query_one('#backup-create',Button)
 # A Partial review keeps Create disabled: stop waiting at once and say why.
 def reviewed():
  return screen._reviewed is not None and (not create.disabled or 'Archive classification: Partial' in coverage(screen))
 try:await until(reviewed,180)
 except TimeoutError:raise AssertionError(str(screen.query_one('#backup-message',Static).render())[:600]) from None
 assert 'Archive classification: Complete' in coverage(screen),partial_cause(screen)
 previous=(app.recovery_service.current() or {}).get('operation_id')
 await press(pilot,screen,'#backup-create')
 def ended():
  state=app.recovery_service.current()
  return state is not None and state['operation_id']!=previous and state['state']!='running'
 await until(ended,240)
 finished=time.monotonic()
 state=app.recovery_service.current()
 # The screen's 5 Hz poll renders the ended operation; a pause lays it out
 # before any screenshot is taken.
 await until(lambda:screen._last_terminal==state['operation_id'],10)
 await pilot.pause()
 print('BACKUP',name,state['state'],tuple(state['issues']),dict(state['result']),
       'after_wait=%.1fs'%(finished-waits[-1]) if waits else 'no_wait',flush=True)
 return screen,state,finished
async def back_to(app,pilot,screen,chat):
 # A refused attempt reopens the app at once: no local pause is left behind
 # (the old code kept producers closed until the 60 s admission ended).
 await until(lambda:storage._pause is None and app._backup_runtime_maintenance is None,10)
 await press(pilot,screen,'#backup-back')
 await until(lambda:app.screen is chat)
def refused_quickly(finished):
 # Measured from the capture's own pause wait: the old code ended only at
 # its 60 s admission deadline.
 elapsed=finished-waits[-1]
 assert elapsed<20,elapsed
async def main():
 app=TldwCli()
 async def no_local_discovery(_config):return ()
 app.console_local_server_discovery=no_local_discovery
 try:
  # 80x24: the status box clips at 5 lines of 76 columns there.
  async with app.run_test(size=(80,24)) as pilot:
   await until(lambda:app._ui_ready,120)
   await until(lambda:app._boot_worker_gate is not None and app._boot_worker_gate.is_drained,120)
   await until(lambda:isinstance(app.screen,ChatScreen) and len(app.screen.query(ConsoleComposerBar))==1,120)
   await asyncio.sleep(2)
   chat=app.screen
   composer=chat.query_one(ConsoleComposerBar)
   if case=='draft':
    composer.focus();await pilot.pause()
    await pilot.press(*'unsaved','space',*'draft')
    try:await until(lambda:composer.draft_text()=='unsaved draft',10)
    except TimeoutError:raise AssertionError((composer.draft_text(),app.focused)) from None
    screen,state,finished=await backup(app,pilot,'refused.tldw-backup.zip')
    assert state['state']=='failed',dict(state)
    assert tuple(state['issues'])==('needs_user_save_discard',),dict(state)
    named=state['result']['pause_refusal']
    # The session draft and the mounted composer both report the one draft.
    assert named=='Unsaved work: Console drafts and attachments, Console composer.',dict(state)
    text=status(screen)
    assert named in text and 'Save or discard' in text,text
    assert TIMEOUT_COPY not in text,text
    # The issue is the status box's last line: shown means nothing is clipped.
    assert 'needs_user_save_discard)' in app.export_screenshot(),text
    refused_quickly(finished)
    await back_to(app,pilot,screen,chat)
    assert composer.draft_text()=='unsaved draft'
    # Replace restore leaves through recovery mode, which checks first.
    notices=[]
    app.notify=lambda message,**options:notices.append(message)
    app._recovery_restart_available=True
    assert app.request_recovery_restart(None,selector) is None
    del app.notify
    assert not app._quit_in_progress and not app._shutting_down
    assert any('Unsaved work: ' in notice and 'Console composer' in notice for notice in notices),notices
    # Discard the draft, then the same Backup completes and verifies.
    composer.focus();await pilot.pause()
    await pilot.press('ctrl+u')
    await until(lambda:composer.draft_text()=='',10)
    screen,state,_=await backup(app,pilot,'cleared.tldw-backup.zip')
    assert state['state']=='succeeded',dict(state)
    assert state['result']['archive_verified'] is True,dict(state)
    assert (Path.home()/'cleared.tldw-backup.zip').is_file()
   else:
    from tldw_chatbook.Chat import console_voice_process as voice
    from tldw_chatbook.STT import speech_model_artifacts as speech
    original_drain=speech.ResidentSpeechModels._maintenance_drain
    async def short_drain(self,deadline):
     # The busy holder is waited for until the monitor's 30 s budget ends;
     # only that wait is shortened here.
     return await original_drain(self,min(deadline,time.monotonic()+1))
    speech.ResidentSpeechModels._maintenance_drain=short_drain
    MEETING='A meeting is still transcribing; run Backup after it ends.'
    class Meeting:
     def release_idle_managed_speech_model(self,timeout):return MEETING
    meeting=Meeting()
    speech.resident_speech_models.register(meeting)
    screen,state,finished=await backup(app,pilot,'meeting.tldw-backup.zip')
    assert state['state']=='failed',dict(state)
    assert tuple(state['issues'])==('speech_model_in_use',),dict(state)
    assert state['result']['pause_refusal']==MEETING,dict(state)
    text=status(screen)
    assert MEETING in text and TIMEOUT_COPY not in text,text
    # The issue is the status box's last line: shown means nothing is clipped.
    assert 'speech_model_in_use)' in app.export_screenshot(),text
    refused_quickly(finished)
    await back_to(app,pilot,screen,chat)
    speech.resident_speech_models._holders.discard(meeting)
    # Hands-free that ended without its voice child confirmed gone keeps
    # its model lease for the life of the process.
    class Lease:
     closed=0
     def close(self):self.closed+=1
    lease=Lease()
    hands_free=voice.ConsoleVoiceProcess(voice.DeviceLease())
    speech.resident_speech_models.register(hands_free)
    hands_free._speech_model_lease_held=lease
    hands_free._spawn_dispatched.set()
    evidence=await hands_free._close()
    assert not evidence.confirmed and lease.closed==0
    screen,state,finished=await backup(app,pilot,'hands-free.tldw-backup.zip')
    assert tuple(state['issues'])==('speech_model_in_use',),dict(state)
    text=status(screen)
    assert 'Restart Chatbook' in text,text
    assert 'Hands-free voice is running' not in text and TIMEOUT_COPY not in text,text
    assert 'speech_model_in_use)' in app.export_screenshot(),text
    refused_quickly(finished)
    await back_to(app,pilot,screen,chat)
    speech.resident_speech_models._holders.discard(hands_free)
 finally:
  if getattr(app,'_recovery_service',None) is not None:await asyncio.to_thread(app.recovery_service.close)
 assert not blocked_attempts(),blocked_attempts()
asyncio.run(main())
print('retired and reopened')
'''


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("case", ["draft", "speech"])
def test_a_refused_backup_names_what_to_do_without_waiting_out_the_deadline(
    tmp_path, case, native_package
):
    """AC #1, #2, #4, #5: the save-or-discard / holder copy, never the timeout.

    The installed package, as in ``test_first_note_backup``, gives a whole
    profile Complete coverage; a source checkout lacks packaged assets.
    """
    _run(
        tmp_path,
        case,
        "refusal",
        script=_SCRIPT,
        timeout=180,
        installed_package=native_package,
    )
