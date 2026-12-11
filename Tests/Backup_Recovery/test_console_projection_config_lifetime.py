"""A Console tick shares checked config reads and retires before yielding."""

import pytest

from Tests.Backup_Recovery.test_console_config_sync_lifetime import _WORKER_RETRY
from Tests.Backup_Recovery.test_home_citation_retirement import _run

_PROJECTION = _WORKER_RETRY.split("async def main():")[0] + r'''
Admission.pause_requested=original_probe
events=[];owners=[];visible=[]
def rail(**kwargs):
 owner=raw.current_operation()
 value=config.get_cli_setting('general','users_name')
 events.append(('rail',value));owners.append(owner)
 return value
def summary():
 owners.append(raw.current_operation())
 events.append(('summary',config.get_cli_setting('general','users_name')))
 if case=='config_error':fail_native_config_write()
 if case in {'ui_error','config_error'}:raise fail
 if case=='selector_change':
  os.environ['TLDW_CONFIG_PATH']=str(home/'other.toml')
  config.get_cli_setting('general','users_name')
screen._current_console_rail_state=rail
screen._sync_console_settings_summary=summary
screen._sync_console_rail_visibility_if_changed=visible.append
original_read=screen._build_console_control_state
def control(context):
 events.append(('control',config.get_cli_setting('general','users_name')))
 return original_read(context)
screen._build_console_control_state=control
def retired():
 assert raw.current_operation() is None,'config retained across await'
 assert not storage._raw_operations
 assert all(owner not in raw._states for owner in owners)
async def tabs():
 retired()
 await asyncio.sleep(0)
screen._sync_console_native_session_tabs=tabs
# Since PR #3023 (14e13bb82c; AC10 of
# Docs/superpowers/plans/2026-10-11-pr3023-current-dev-integration.md) a tick
# publishes the session tabs before its projection, so the session change
# lands on the transcript's await, the first stubbed await after the checked
# projection.
async def transcript():
 retired()
 assert config.save_setting_to_cli_config('general','users_name','after session change')
 await asyncio.sleep(0)
screen._sync_native_console_transcript=transcript
async def main():
 try:await screen._sync_native_console_chat_ui()
 except ValueError as error:
  assert case in {'ui_error','config_error'} and error is fail
 except bootstrap.RecoveryRequired:
  assert case=='selector_change'
 else:assert case=='current'
 assert owners[0] is not None,'summary reads precede the checked projection lifetime'
 # Since 638dc66611 (TASK-35610, PR #3166) the control bar builds the rail
 # state after the inspector's, so the summary leads the projection and the
 # rail closes it.
 if case=='current':
  assert owners[1] is owners[0],'rail reacquires config outside the summary lifetime'
  assert events==[('summary','fixture'),('control','fixture'),('rail','fixture'),('control','fixture'),('rail','after session change')],events
  assert all(owner is owners[0] for owner in operations[:2])
  assert operations[2:]==[None,None],'mode-bar reads must remain outside the projection lifetime'
  # Since TASK-35444 (267413eb56, PR #3175) the post-await rail visibility
  # reads checked config, not a live load_settings(): its own lifetime.
  assert owners[-1] is not None and owners[-1] is not owners[0],'post-await rail must use fresh independent config'
  assert owners[-1] not in raw._states
  assert visible==['fixture','after session change']
  assert rendered==[('fixture','fixture')]
 else:
  assert not rendered and not operations and not visible
  assert events==[('summary','fixture')] and len(owners)==1,events
 assert not scheduled and not workers and not screen._console_sync_in_progress
 assert raw.current_operation() is None and not storage._raw_operations
 assert all(owner not in raw._states for owner in owners),'projection lifetime left participant state'
 if case!='selector_change':
  participant=raw._raw_participant(config)
  participant.close_admission()
  try:assert participant.drain(time.monotonic()+1) is (case!='config_error')
  finally:participant.resume()
try:asyncio.run(main())
finally:
 os.environ['TLDW_CONFIG_PATH']=str(selected)
 storage._shutdown()
print('retired and reopened')
'''


@pytest.mark.parametrize("case", ["current", "ui_error", "config_error", "selector_change"])
def test_console_projection_retires_config_before_async_session_change(tmp_path, case):
    _run(tmp_path, case, "config-sync", script=_PROJECTION, timeout=40)


_PAUSED_PROJECTION = _WORKER_RETRY.replace(
    "async def main():",
    r'''
projection_reads=[]
def rail(**kwargs):
 projection_reads.append('rail')
 return config.get_cli_setting('general','users_name')
def summary():
 projection_reads.append('summary')
 config.get_cli_setting('general','users_name')
screen._current_console_rail_state=rail
screen._sync_console_settings_summary=summary
async def main():''',
).replace(
    "assert native_requested and not rendered and not operations",
    "assert native_requested and not rendered and not operations and not projection_reads",
).replace(
    "assert rendered==[(expected,expected)]",
    "assert rendered==[(expected,expected)]\n assert projection_reads==['summary','rail','rail']",
)


def test_native_pause_defers_rail_summary_and_controls_until_fresh_replay(tmp_path):
    _run(tmp_path, "native-worker", "config-sync", script=_PAUSED_PROJECTION, timeout=40)
