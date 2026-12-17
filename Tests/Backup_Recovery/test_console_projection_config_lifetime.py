"""A Console tick shares checked config reads and retires before yielding."""

import pytest

from Tests.Backup_Recovery.test_console_config_sync_lifetime import _WORKER_RETRY
from Tests.Backup_Recovery.test_home_citation_retirement import _run

_RETIREMENT = r"""
def check_retirement_on_next_turn(after=None):
    owner = raw.current_operation()
    assert owner is not None, 'summary must own a checked config operation'

    async def check():
        # This task cannot see another task's current_operation(). Check the
        # actual owner captured in the summary against both native registries.
        assert owner not in raw._states and owner not in storage._raw_operations, (
            'projection config operation retained across await'
        )
        assert not storage._raw_operations
        if after is not None:
            after()

    return asyncio.create_task(check())
"""

_PROJECTION = (
    _WORKER_RETRY.split("async def main():")[0]
    + _RETIREMENT
    + r"""
Admission.pause_requested = original_probe
events = []
owners = []
visible = []
changed = None


def observe(stage):
    owner = raw.current_operation()
    value = config.get_cli_setting('general', 'default_theme')
    events.append((stage, value))
    owners.append(owner)
    return value


def change_after_projection():
    # On success the worker yields before updating the mode bar. On failure
    # its caller regains control and awaits the scheduled check below.
    assert screen._console_sync_in_progress is (case == 'current')
    if case == 'selector_change':
        assert os.environ['TLDW_CONFIG_PATH'] == str(home / 'other.toml')
        os.environ['TLDW_CONFIG_PATH'] = str(selected)
    else:
        # A new successful save can clear the prior persistence error. Check
        # the real participant's drain result before writing the new value.
        participant = raw._raw_participant(config)
        participant.close_admission()
        try:
            assert participant.drain(time.monotonic() + 1) is (case != 'config_error')
        finally:
            participant.resume()
    assert config.save_setting_to_cli_config('general', 'default_theme', 'after session change')
    events.append(('changed', config.get_cli_setting('general', 'default_theme')))


async def tabs():
    assert raw.current_operation() is None and not storage._raw_operations
    assert not events, 'session tabs must be published before the checked projection'
    events.append(('tabs', config.get_cli_setting('general', 'default_theme')))
    await asyncio.sleep(0)


original_transcript = screen._sync_native_console_transcript


async def transcript():
    assert changed is not None, 'the checked projection must precede the transcript'
    assert raw.current_operation() is None and not storage._raw_operations
    return await original_transcript()


def summary():
    global changed
    observe('summary')
    changed = check_retirement_on_next_turn(change_after_projection)
    if case == 'config_error':
        fail_native_config_write()
    if case in {'ui_error', 'config_error'}:
        raise fail
    if case == 'selector_change':
        os.environ['TLDW_CONFIG_PATH'] = str(home / 'other.toml')
        config.get_cli_setting('general', 'default_theme')


def rail(**kwargs):
    return observe('rail')


original_read = screen._build_console_control_state


def control(context):
    observe('control')
    return original_read(context)


screen._sync_console_native_session_tabs = tabs
screen._sync_native_console_transcript = transcript
screen._sync_console_settings_summary = summary
screen._build_console_control_state = control
screen._current_console_rail_state = rail
screen._sync_console_rail_visibility_if_changed = visible.append


async def main():
    try:
        assert await screen._sync_native_console_chat_ui()
    except ValueError as error:
        assert case in {'ui_error', 'config_error'} and error is fail
    except bootstrap.RecoveryRequired:
        assert case == 'selector_change'
    else:
        assert case == 'current'
    assert changed is not None, 'the sync must reach the checked projection'
    await changed
    if case == 'current':
        assert events == [
            ('tabs', 'fixture'), ('summary', 'fixture'), ('control', 'fixture'),
            ('rail', 'fixture'), ('changed', 'after session change'),
            ('control', 'after session change'), ('rail', 'after session change'),
        ], events
        projection = owners[0]
        assert owners[:3] == [projection, projection, projection]
        assert operations == [projection, projection, None, None]
        assert owners[3] is None, 'the mode bar reads outside the projection'
        assert owners[4] is not None and owners[4] is not projection
        assert visible == ['fixture', 'after session change']
        assert rendered == [('fixture', 'fixture')]
    else:
        assert events == [
            ('tabs', 'fixture'), ('summary', 'fixture'), ('changed', 'after session change'),
        ], events
        assert not rendered and not operations and not visible
    assert not scheduled and not workers and not screen._console_sync_in_progress
    assert raw.current_operation() is None and not storage._raw_operations
    assert all(owner not in raw._states for owner in owners)


try:
    asyncio.run(main())
finally:
    os.environ['TLDW_CONFIG_PATH'] = str(selected)
    storage._shutdown()
print('retired and reopened')
"""
)


@pytest.mark.parametrize(
    "case", ["current", "ui_error", "config_error", "selector_change"]
)
def test_console_projection_retires_config_before_async_session_change(tmp_path, case):
    _run(tmp_path, case, "config-sync", script=_PROJECTION, timeout=40)


_WORKER_BODY, _WORKER_CLEANUP = _WORKER_RETRY.split("try:asyncio.run(main())")
_PAUSED_PROJECTION = (
    _WORKER_BODY
    + _RETIREMENT
    + r"""
projection_reads = []
replay_checked = None


def record(stage):
    global replay_checked
    assert native_requested and finished.is_set(), 'native maintenance must defer the projection'
    if stage == 'summary':
        replay_checked = check_retirement_on_next_turn()
    value = config.get_cli_setting('general', 'default_theme')
    projection_reads.append((stage, value))
    return value


screen._current_console_rail_state = lambda **kwargs: record('rail')
screen._sync_console_settings_summary = lambda: record('summary')


async def verify_replay():
    await main()
    assert replay_checked is not None
    await replay_checked
    assert projection_reads == [
        ('summary', 'new external request'),
        ('rail', 'new external request'),
        ('rail', 'new external request'),
    ], projection_reads


try:asyncio.run(verify_replay())"""
    + _WORKER_CLEANUP
)


def test_native_pause_defers_rail_summary_and_controls_until_fresh_replay(tmp_path):
    # The external request saves a different value after admission reopens,
    # while the coalesced retry still owns the pending whole sync.
    _run(
        tmp_path,
        "native-worker-external",
        "config-sync",
        script=_PAUSED_PROJECTION,
        timeout=40,
    )
