"""An external config edit is read while the app runs (TASK-34700, TASK-34943).

Two caches stood between an edit made outside the app and the next read:

* The CLI bootstrap cache (``get_cli_setting``) compares the file's
  (mtime_ns, size) at most once per ``_CONFIG_STAT_THROTTLE_SECONDS``. The
  check answered True once and restarted the window, so the warm hit (or any
  probe that called it) used the True up, and the guarded bootstrap's own
  check inside the same window answered False and served the stale cache. The
  stamp never moved, so every later window repeated this (TASK-34700).
* The settings cache (``load_settings``) compared only the file's identity
  (device, inode, type, mode, owner, links), never its mtime or size, so an
  edit that kept the same inode was never seen, and a rebuild could still
  take the stale bootstrap (TASK-34943).

Every case runs in a fresh process with the shipped 1.0 s throttle, through
the isolated-profile harness, and edits the file the way another process
does: straight to disk, never through the app's save path.
"""

from __future__ import annotations

import pytest

from Tests.Backup_Recovery.config_test_support import select_config_source
from Tests.Backup_Recovery.test_bound_config_companions import _SCRIPT
from Tests.Backup_Recovery.test_home_citation_retirement import _run

# The edits change [general] edited, not users_name: an external edit of the
# profile's name or data folder applies on next launch (TASK-34700 code
# review, Important 1; the broken-save cases below cover that refusal).
_PROFILE = _SCRIPT.split("assert config.get_cli_setting")[0].replace(
    'users_name="fixture"\\n', 'users_name="fixture"\\nedited="fixture"\\n'
) + r"""
import time
assert config._CONFIG_STAT_THROTTLE_SECONDS == 1.0
WINDOW = 1.1

def edit_in_place(new):
    # Rewrite the same inode, as an editor saving in place does.
    before = os.stat(selected).st_ino
    with open(selected, 'r+', encoding='utf-8') as handle:
        text = handle.read()
        handle.seek(0)
        handle.write(text.replace('edited="fixture"', 'edited="' + new + '"'))
        handle.truncate()
    assert os.stat(selected).st_ino == before

def replace_atomically(new):
    # Another process saving by temp file and rename: a new inode.
    staged = selected.with_name('config.toml.staged')
    staged.write_text(selected.read_text().replace('edited="fixture"', 'edited="' + new + '"'))
    staged.chmod(0o600)
    before = os.stat(selected).st_ino
    os.replace(staged, selected)
    assert os.stat(selected).st_ino != before

def cli():
    return config.get_cli_setting('general', 'edited')

def settings():
    return config.load_settings()['general']['edited']

assert cli() == 'fixture' and settings() == 'fixture'
time.sleep(WINDOW)
assert cli() == 'fixture'  # one stat window passes with nothing changed
"""

_DONE = "\nprint('retired and reopened')\n"

_GET_CLI_SETTING = _PROFILE + r"""
edit_in_place('edited-in-place')
time.sleep(WINDOW)
first = cli()
installed = config._CONFIG_CACHE
stamp_matches = config._CONFIG_FILE_STAMP == config._current_config_file_stamp(selected)
again = cli()  # same window: the re-read retired the verdict
same_window_kept = config._CONFIG_CACHE is installed
time.sleep(WINDOW)
later = cli()
report = (
    f'first={first!r} again={again!r} later={later!r} '
    f'stamp_matches={stamp_matches} same_window_kept={same_window_kept}'
)
print(report)
assert first == 'edited-in-place', 'edit_swallowed: ' + report
assert stamp_matches, 'stamp_not_refreshed: ' + report
assert again == 'edited-in-place' and same_window_kept, 're_read_inside_the_window: ' + report
assert later == 'edited-in-place' and config._CONFIG_CACHE is installed, 're_read_every_window: ' + report
""" + _DONE

_ONE_ANSWER_PER_WINDOW = _PROFILE + r"""
edit_in_place('edited-in-place')
time.sleep(WINDOW)
verdicts = [config._external_edit_detected(selected) for _ in range(3)]
report = f'verdicts={verdicts}'
print(report)
assert verdicts == [True, True, True], 'verdict_used_up: ' + report
""" + _DONE

_PROBE = _PROFILE + r"""
edit_in_place('edited-in-place')
time.sleep(WINDOW)
# Callers outside the read path that ask the warm-hit question first.
PROBE
seen = cli()
report = f'seen={seen!r}'
print(report)
assert seen == 'edited-in-place', 'probe_swallowed_the_edit: ' + report
""" + _DONE

_PROBES = {
    "config_read_would_wait": "assert config.config_read_would_wait() is False",
    "warm_hit_probe": "assert config._warm_config_cache_hit() is None",
}

_SETTINGS = _PROFILE + r"""
<<EDIT>>
<<WAIT>>
# Every throttled stat writes a new verdict object, so the same object after
# the reads proves none of them left the window (review r1: a stall over
# 1.0 s at high load would otherwise let the bootstrap's own check pass
# these cases without the rebuild's forced re-read).
verdict = config._CONFIG_EDIT_VERDICT
seen = [<<READS>>]
inside = config._CONFIG_EDIT_VERDICT is verdict
time.sleep(WINDOW)
later = [settings(), cli()]
report = f'seen={seen} later={later} inside={inside}'
print(report)
assert inside or not <<INSIDE>>, 'not_inside_the_window (inconclusive): ' + report
assert seen == ['edited-in-place', 'edited-in-place'], 'settings_stale: ' + report
assert later == seen, 'settings_stale_later: ' + report
""" + _DONE

_IN_PLACE = "edit_in_place('edited-in-place')"
_ORDERS = {
    "settings_first": (_IN_PLACE, "time.sleep(WINDOW)", "settings(), cli()", False),
    "cli_first": (_IN_PLACE, "time.sleep(WINDOW)", "cli(), settings()", False),
    # Inside the window the profile's last read opened: the bootstrap's own
    # check is not due, so only the rebuild can see that its stamp is stale.
    "settings_inside_the_window": (_IN_PLACE, "pass", "settings(), settings()", True),
    # TASK-34100.5.3.2.7's other route: a new inode rebuilt settings, but
    # from the stale bootstrap, and stamped them with the new identity.
    "atomic_replace_inside_the_window": (
        "replace_atomically('edited-in-place')",
        "pass",
        "settings(), settings()",
        True,
    ),
}

_RENAMED_BACK = _PROFILE + r"""
original = os.stat(selected).st_ino
aside = selected.with_name('config.toml.aside')
os.rename(selected, aside)
selected.write_text(aside.read_text(encoding='utf-8'), encoding='utf-8')
selected.chmod(0o600)
assert os.stat(selected).st_ino != original
with open(aside, 'r+', encoding='utf-8') as handle:
    text = handle.read()
    handle.seek(0)
    handle.write(text.replace('edited="fixture"', 'edited="renamed-back-in"'))
    handle.truncate()
os.rename(aside, selected)
assert os.stat(selected).st_ino == original  # the config's old identity, new content
time.sleep(WINDOW)
seen = [settings(), cli()]
report = f'seen={seen}'
print(report)
assert seen == ['renamed-back-in', 'renamed-back-in'], 'renamed_back_stale: ' + report
""" + _DONE

_BROKEN_THEN_REPAIRED = _PROFILE + r"""
opens = {'n': 0}
real_open = config.open_private_binary

def counted_open(*args, **kwargs):
    opens['n'] += 1
    return real_open(*args, **kwargs)

config.open_private_binary = counted_open
errors = []
from loguru import logger as _logger
_logger.add(  # the parse error, or (code review) the refusal that reports it
    lambda message: errors.append(1)
    if 'Error decoding CLI TOML' in message or 'the running settings were kept' in message
    else None,
    level='WARNING',
)
with open(selected, 'r+', encoding='utf-8') as handle:
    text = handle.read()
    handle.seek(0)
    handle.write(text.replace('[general]', '[general'))  # a mid-edit break
    handle.truncate()
time.sleep(WINDOW)
broken = {cli() for _ in range(50)} | {settings() for _ in range(5)}
broken_io = (opens['n'], len(errors))
failure_recorded = config.get_config_load_failure() is not None
edit_in_place('still-broken')  # a second broken save: a new stamp
time.sleep(WINDOW)
broken |= {cli() for _ in range(20)} | {settings() for _ in range(2)}
second_io = (opens['n'], len(errors))
with open(selected, 'r+', encoding='utf-8') as handle:
    text = handle.read()
    handle.seek(0)
    handle.write(text.replace('[general', '[general]', 1).replace('still-broken', 'repaired'))
    handle.truncate()
time.sleep(WINDOW)
repaired = [cli(), settings()]
report = (
    f'broken={sorted(broken)} broken_io={broken_io} second_io={second_io} '
    f'failure_recorded={failure_recorded} repaired={repaired} '
    f'failure_after_repair={config.get_config_load_failure()}'
)
print(report)
assert broken == {'fixture'}, 'last_good_not_served: ' + report
assert failure_recorded, 'failure_not_recorded: ' + report
# Review r1 (F1): each broken save is opened, parsed and logged once, not on
# every read while it stays broken (55 opens and 55 tracebacks before).
assert broken_io == (1, 1), 'reparsed_while_unchanged: ' + report
assert second_io == (2, 2), 'new_break_not_parsed_once: ' + report
assert repaired == ['repaired', 'repaired'], 'repair_not_read: ' + report
assert config.get_config_load_failure() is None, 'failure_kept: ' + report
""" + _DONE

_BROKEN_SAVE_WHILE_RUNNING = _PROFILE + r"""
import sqlite3
errors, refusals = [], []
from loguru import logger as _logger
_logger.add(
    lambda message: errors.append(1) if 'Error decoding CLI TOML' in message else None,
    level='ERROR',
)
_logger.add(
    lambda message: refusals.append(1) if 'the running settings were kept' in message else None,
    level='WARNING',
)
sealed = None
if '<<SAVE>>' == 'undecryptable':  # review r1: a value this session's password cannot open
    assert config.enable_config_encryption('pw-4198')
    config.set_encryption_password('pw-4198')
    assert cli() == 'fixture' and settings() == 'fixture'  # installed again, decrypted
    sealed = (
        selected.read_text(encoding='utf-8') + '[g20_sealed]\nvalue = "'
        + config.get_encryption_module().ENCRYPTION_PREFIX + 'bm90LWEtcmVhbC1jaXBoZXJ0ZXh0"\n'
    ).encode('utf-8')
good = selected.read_text(encoding='utf-8')
user_dir = config.get_user_data_dir()
models = config.get_model_cache_dir()
workflows = config.get_workflows_db_path()
installed = config._CONFIG_CACHE

def attempt(read):
    try:
        return read()
    except Exception as error:
        return f'raised {type(error).__name__}: {error}'

def profile_folders():
    return {str(path) for path in Path.home().parent.rglob('default_user')}

folders = profile_folders()
# A save read before it finished, written in place. The edit it was saving
# adds a number, a comment and a value with a two-byte character.
edit = (
    good.replace('[paths]\n', 'g20_retries = 12345\n# g20: the paths table follows\n[paths]\n')
    + '[g20]\nnote = "Zo\u00eb"\n'
).encode('utf-8')
unfinished = sealed if sealed is not None else {
    'truncated': edit[: edit.index(b'data_dir="') + len('data_dir="') + 3],  # inside a string
    'cut_multibyte': edit[: edit.index('\u00eb'.encode('utf-8')) + 1],  # inside a character
    'partial_bom': b'\xef\xbb',  # two of a byte order mark's three bytes
    'empty': b'',  # truncated by the editor, nothing written yet
    'header_only': b'# tldw_chatbook configuration\n',  # only the opening comment
    # Code review (Important 1): cut where TOML is still valid, the save
    # drops the profile's name or data folder.
    'after_general_header': edit[: edit.index(b'users_name')],  # {'general': {}}
    'before_paths': edit[: edit.index(b'[paths]')],
    'inside_number': edit[: edit.index(b'12345') + 2],
    'inside_comment': edit[: edit.index(b'# g20') + 5],
    # A whole, deliberate edit that renames the profile, or names it badly.
    'renamed_user': edit.replace(b'users_name="fixture"', b'users_name="renamed"'),
    'non_string_name': edit.replace(b'users_name="fixture"', b'users_name=5'),
    # Stores outside profile_paths.DATABASE_PATHS (code review re-review).
    'moved_workflows': edit + b'[database]\nworkflows_db_path="/elsewhere/wf.db"\n',
    'moved_vector_store': (
        edit + b'[AppRAGSearchConfig.rag.vector_store]\npersist_directory="/elsewhere/chroma"\n'
    ),
    # Review r1: valid TOML the load pipeline itself fails on; and a whole save
    # by unlink and create, read between the two.
    'encryption_not_a_table': b'encryption = 5\n' + edit,
    'missing_at_open': edit,
}['<<SAVE>>']
with open(selected, 'r+b') as handle:
    handle.write(unfinished)
    handle.truncate()
missing = '<<SAVE>>' == 'missing_at_open'
if missing:
    real_open = config.open_private_binary
    def racing_open(path, *args, **kwargs):
        config.open_private_binary = real_open
        os.unlink(path)  # an unlink-and-create save, read between the two
        return real_open(path, *args, **kwargs)
    config.open_private_binary = racing_open
time.sleep(WINDOW)
seen = <<FIRST>>()  # the first read after the window re-reads the broken save
created = None
if missing:  # the editor's create, after the read found no file
    created = selected.exists()
    selected.write_bytes(unfinished)
    selected.chmod(0o600)
# Raw-participant reads select the profile from the installed config cache.
broken = {
    'user_dir': attempt(config.get_user_data_dir),
    'models': attempt(config.get_model_cache_dir),
    'workflows': attempt(config.get_workflows_db_path),
    'settings': attempt(settings),
    # TASK-51637: Console's store check parsed the broken file, so Console failed.
    'console_stores': attempt(config.preflight_selected_console_stores),
}
# It still refuses an incompatible store, and looks at the running profile's.
store = config.get_workspaces_db_path()
preview = sqlite3.connect(store)
preview.executescript(
    'CREATE TABLE schema_version(version INTEGER);'
    'INSERT INTO schema_version VALUES (9);'
    'CREATE TABLE mobile_consolidation_batches(id INTEGER);'
)
preview.close()
os.chmod(store, 0o600)
refused = attempt(config.preflight_selected_console_stores)
time.sleep(WINDOW)
next_window = [cli(), attempt(config.get_user_data_dir)]
kept = config._CONFIG_CACHE is installed
failure = config.get_config_load_failure()
asides = sorted(path.name for path in selected.parent.glob('config.toml.corrupt-*'))
logged = (len(refusals), len(errors))
reason = {
    'truncated': 'is not valid TOML', 'undecryptable': 'could not be decrypted',
    'encryption_not_a_table': 'could not be loaded',
}.get('<<SAVE>>', 'is empty or incomplete')
if '<<SAVE>>' in {
    'after_general_header', 'before_paths', 'inside_number', 'inside_comment',
    'renamed_user', 'non_string_name', 'moved_workflows', 'moved_vector_store',
}:
    reason = 'profile and storage changes apply on next launch'
strays = sorted(profile_folders() - folders)
back = ((config._CONFIG_CACHE or {}).get('g20') or {}).get('note')
# The repair is a valid save, picked up in the next window.
with open(selected, 'r+', encoding='utf-8') as handle:
    handle.write(good.replace('[general]\n', '[general]\ng20_marker = "repaired"\n'))
    handle.truncate()
time.sleep(WINDOW)
repaired = [config.get_cli_setting('general', 'g20_marker'), cli(), settings()]
report = (
    f'seen={seen!r} broken={broken} next_window={next_window} kept={kept} '
    f'failure={failure} asides={len(asides)} logged={logged} strays={strays} repaired={repaired} '
    f'created={created} back={back!r} '
    f'failure_after_repair={config.get_config_load_failure()}'
)
print(report)
assert seen == 'fixture', 'last_good_not_served: ' + report
assert broken == {
    'user_dir': user_dir, 'models': models, 'workflows': workflows, 'settings': 'fixture',
    'console_stores': None,
}, (
    'running_config_lost: ' + report
)
assert str(refused).startswith('raised IncompatiblePreviewError'), f'store_not_refused: {refused}'
assert next_window == ['fixture', user_dir] and (kept or missing), 'cache_not_kept: ' + report
assert strays == [], 'profile_folder_moved: ' + report
if missing:
    # Review r1: never created mid-run, nothing recorded; the save is read once
    # it is back, as a file still being written is.
    assert (created, failure, logged, len(asides)) == (False, None, (0, 0), 0), (
        'missing_file_created_or_recorded: ' + report
    )
    assert back == 'Zo\u00eb', 'save_not_read_once_back: ' + report
else:
    # Code review (Minors 3, 5): said once, in plain words; the save is still
    # on disk, so no copy is made of it.
    assert failure is not None and reason in failure.message, 'failure_not_recorded: ' + report
    assert 'the running settings were kept' in failure.message, 'failure_unclear: ' + report
    assert (logged, len(asides)) == ((1, 0), 0), 'not_one_warning_and_no_copy: ' + report
assert repaired == ['repaired', 'fixture', 'fixture'], 'repair_not_read: ' + report
assert config.get_config_load_failure() is None, 'failure_kept: ' + report
""" + _DONE

_REWRITE = r"""
def rewrite(text):
    with open(selected, 'r+', encoding='utf-8') as handle:
        handle.write(text)
        handle.truncate()
"""

_SAVED_WHILE_IT_WAS_READ = _PROFILE + _REWRITE + r"""
edit_in_place('edited-in-place')
read_text = selected.read_text(encoding='utf-8')
real_merge = config._merge_user_config_over_shipped_defaults
pending = [read_text.replace('"edited-in-place"', '"saved-during-the-read"')]

def merge_then_the_next_save_lands(raw):
    merged = real_merge(raw)
    if pending:
        # The editor's next save lands after the read took the file and
        # before the read stamped it (review r2: the stamp was taken there).
        rewrite(pending.pop())
    return merged

config._merge_user_config_over_shipped_defaults = merge_then_the_next_save_lands
time.sleep(WINDOW)
first = cli()
injected = not pending
config._merge_user_config_over_shipped_defaults = real_merge
time.sleep(WINDOW)
later = [cli(), settings()]
report = f'first={first!r} injected={injected} later={later}'
print(report)
assert injected, 'save_not_injected: ' + report
assert first == 'edited-in-place', 'not_read_before_the_save: ' + report
assert later == ['saved-during-the-read'] * 2, 'edit_missed_for_good: ' + report
""" + _DONE

_FINISHED_WHILE_IT_FAILED = _PROFILE + _REWRITE + r"""
good = selected.read_text(encoding='utf-8')
pending = [good.replace('edited="fixture"', 'edited="finished"')]

def the_save_finishes(message):
    if pending and 'the running settings were kept' in message:
        # The editor completes its save after the parse failed and before
        # the failure was stamped (review r2: the failed-parse stamp). The
        # refusal's own warning is said between the two.
        rewrite(pending.pop())

from loguru import logger as _logger
sink = _logger.add(the_save_finishes, level='WARNING')
rewrite(good.replace('[general]', '[general'))  # half-way through the save
time.sleep(WINDOW)
first = cli()
injected = not pending
_logger.remove(sink)
time.sleep(WINDOW)
later = [cli(), settings()]
failure = config.get_config_load_failure()
report = f'first={first!r} injected={injected} later={later} failure={failure}'
print(report)
assert injected, 'save_not_injected: ' + report
assert first == 'fixture', 'last_good_not_served: ' + report
assert later == ['finished', 'finished'] and failure is None, (
    'finished_save_never_read: ' + report
)
""" + _DONE

_SAVED_WHILE_IT_WAS_PARSED = _PROFILE + _REWRITE + r"""
good = selected.read_text(encoding='utf-8')
later_save = good.replace('edited="fixture"', 'edited="saved-while-parsed"')
refusals, loads, pending = [], [], [later_save]
from loguru import logger as _logger
_logger.add(
    lambda message: refusals.append(1) if 'the running settings were kept' in message else None,
    level='WARNING',
)
real_load = config.tomllib.load

def load_while_the_next_save_lands(stream):
    try:
        return real_load(stream)
    finally:
        if os.fstat(stream.fileno()).st_ino == os.stat(selected).st_ino:
            loads.append(1)
            if pending:
                # The editor's next write lands while this read is still
                # taking the file (code review, Important 1b).
                rewrite(pending.pop())

rewrite(<<START>>)
config.tomllib.load = load_while_the_next_save_lands
installs, stamp = config._CONFIG_CACHE_INSTALLS, config._CONFIG_FILE_STAMP
time.sleep(WINDOW)
first = cli()
injected = not pending
untouched = (
    config._CONFIG_CACHE_INSTALLS == installs,
    config._CONFIG_FILE_STAMP is stamp,
    config.get_config_load_failure() is None,
    len(refusals) == 0,
)
again = cli()  # the same window
loads_in_window = len(loads)
config.tomllib.load = real_load
time.sleep(WINDOW)
later = [cli(), settings()]
report = (
    f'first={first!r} again={again!r} injected={injected} untouched={untouched} '
    f'loads_in_window={loads_in_window} later={later} refusals={len(refusals)}'
)
print(report)
assert injected, 'save_not_injected: ' + report
assert first == again == 'fixture', 'took_an_unsettled_read: ' + report
assert untouched == (True, True, True, True), 'recorded_an_unsettled_read: ' + report
assert loads_in_window == 1, 'reread_inside_the_window: ' + report
assert later == ['saved-while-parsed'] * 2, 'settled_save_not_read: ' + report
""" + _DONE

_QUEUED_READERS = _PROFILE + r"""
import threading
edit_in_place('edited-in-place')
merges, saw_the_edit = [], set()
real_merge = config._merge_user_config_over_shipped_defaults
real_detect = config._external_edit_detected

def slow_merge(raw):
    merges.append(1)
    time.sleep(0.3)  # the first re-read holds the lock; the others queue on it
    return real_merge(raw)

def detect(path):
    seen = real_detect(path)
    if seen:
        saw_the_edit.add(threading.get_ident())
    return seen

config._merge_user_config_over_shipped_defaults = slow_merge
config._external_edit_detected = detect
installs = config._CONFIG_CACHE_INSTALLS
time.sleep(WINDOW)
barrier, results = threading.Barrier(8), []

def reader():
    barrier.wait()
    results.append(cli())

threads = [threading.Thread(target=reader) for _ in range(8)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
installed = config._CONFIG_CACHE_INSTALLS - installs
report = (
    f'results={sorted(set(results))} readers={len(results)} queued={len(saw_the_edit)} '
    f'merges={len(merges)} installs={installed}'
)
print(report)
assert len(saw_the_edit) >= 2, 'not_queued (inconclusive): ' + report
assert results == ['edited-in-place'] * 8, 'edit_not_read: ' + report
assert (len(merges), installed) == (1, 1), 'queued_readers_reread: ' + report
""" + _DONE

_SELECTION_UNREADABLE = _PROFILE + r"""
from tldw_chatbook.Backup_Recovery import profile_paths

def attempt(read):
    try:
        return read()
    except Exception as error:
        return f'raised {type(error).__name__}: {error}'

user_dir = config.get_user_data_dir()
installed = config._CONFIG_CACHE
good = selected.read_text(encoding='utf-8')
real_base = profile_paths.selected_default_base_data_dir

def base_cannot_be_looked_at():
    raise <<ERROR>>

# A save cut before [paths]: the edited config has no data_dir, so its
# selection needs the default data folder, which cannot be looked at.
profile_paths.selected_default_base_data_dir = base_cannot_be_looked_at
with open(selected, 'r+', encoding='utf-8') as handle:
    handle.write(good[: good.index('[paths]')])
    handle.truncate()
time.sleep(WINDOW)
seen = attempt(cli)
profile_paths.selected_default_base_data_dir = real_base
failure = config.get_config_load_failure()
after = [attempt(config.get_user_data_dir), config._CONFIG_CACHE is installed]
report = f'seen={seen!r} after={after} failure={failure}'
print(report)
assert seen == 'fixture' and after == [user_dir, True], 'running_config_lost: ' + report
assert failure is not None and 'apply on next launch' in failure.message, (
    'not_refused: ' + report
)
""" + _DONE

_NO_NEW_STATS = _PROFILE + r"""
settings()
counts = {'stat': 0}
real_stat, real_lstat = os.stat, os.lstat

def counted_stat(*args, **kwargs):
    counts['stat'] += 1
    return real_stat(*args, **kwargs)

def counted_lstat(*args, **kwargs):
    counts['stat'] += 1
    return real_lstat(*args, **kwargs)

def measure(read):
    counts['stat'] = 0
    os.stat, os.lstat = counted_stat, counted_lstat
    try:
        read()
    finally:
        os.stat, os.lstat = real_stat, real_lstat
    return counts['stat']

for attempt in range(5):
    cli()  # re-opens a window that lapsed, outside the measurement
    verdict = config._CONFIG_EDIT_VERDICT
    in_window = measure(lambda: [cli() for _ in range(20)])
    # Every throttled stat writes a new verdict: the same object means all
    # 20 reads stayed inside one window (review r1: a stall over 1.0 s at
    # high load made this 1 instead of 0). A stalled attempt is retried.
    if config._CONFIG_EDIT_VERDICT is verdict:
        break
else:
    raise AssertionError('not_inside_the_window (inconclusive) after 5 attempts')
time.sleep(WINDOW)
first_after_window = measure(cli)
warm_settings = measure(settings)
components = len(selected.parents) + 1
report = (
    f'stat_counts in_window={in_window} first_after_window={first_after_window} '
    f'warm_settings={warm_settings} components={components}'
)
print(report)
# Measured on 647f3e6484 (before TASK-34700/34943): 0, 1 and one lstat per
# path component. The fix reads mtime and size from those same calls.
assert (in_window, first_after_window, warm_settings) == (0, 1, components), 'more_io: ' + report
""" + _DONE


def test_get_cli_setting_reads_an_in_place_edit_after_one_window(tmp_path):
    """TASK-34700 AC#1/#2 and TASK-34943 AC#4: the first read after the window
    returns the edit, the stamp then matches the file, and the next window
    serves the same installed config instead of reading the file again."""
    _run(tmp_path, "throttle", "in-place", script=_GET_CLI_SETTING, timeout=60)


def test_the_edit_check_answers_the_same_for_a_whole_window(tmp_path):
    """TASK-34943 AC#3: every check inside one window gets the same answer."""
    _run(tmp_path, "throttle", "one-answer", script=_ONE_ANSWER_PER_WINDOW, timeout=60)


@pytest.mark.parametrize("probe", sorted(_PROBES))
def test_a_probe_inside_the_window_does_not_swallow_the_edit(tmp_path, probe):
    """TASK-34700: ``config_read_would_wait`` and the Console's warm-hit probes
    (``console_context_policy``, ``console_spend_projection``) ask the same
    question as a read; asking it first used the window's only True up."""
    script = _PROBE.replace("PROBE", _PROBES[probe])
    _run(tmp_path, "throttle", probe, script=script, timeout=60)


@pytest.mark.parametrize("order", sorted(_ORDERS))
def test_load_settings_reads_an_in_place_edit(tmp_path, order):
    """TASK-34943 AC#1: an in-place edit keeps the file's identity, which was
    all the settings cache compared. Read first, a rebuild must also re-read
    the bootstrap rather than take its stale cache; an atomic replace, which
    did change the identity, rebuilt from that stale cache."""
    edit, wait, reads, inside = _ORDERS[order]
    script = (
        _SETTINGS.replace("<<EDIT>>", edit)
        .replace("<<WAIT>>", wait)
        .replace("<<READS>>", reads)
        .replace("<<INSIDE>>", str(inside))
    )
    _run(tmp_path, "settings", order, script=script, timeout=60)


def test_a_file_renamed_back_with_its_old_identity_is_read_again(tmp_path):
    """TASK-34943 AC#2: rename the config aside (inode X0), write a new one
    (X1), edit the aside in place, and rename it back: X0 again, new content."""
    _run(tmp_path, "settings", "renamed-back", script=_RENAMED_BACK, timeout=60)


def test_a_mid_edit_break_keeps_the_last_good_config_until_it_is_repaired(tmp_path):
    """TASK-26036's promise, now that an external edit is re-read: every read
    of a file saved broken serves the last good config, never built-in
    defaults, the failure is recorded, and the repair is read after the
    window. The first failed read emptied the cache, so the second found
    nothing to retain and served defaults (``users_name`` became
    ``default_user``). A broken file still leaves config cold, as TASK-36511
    designs for, but each broken save is opened, parsed and logged once:
    review r1 measured 100 reads of a broken 2,646-line profile at 1,084 ms
    and 401 log records while every cold read parsed it again."""
    _run(tmp_path, "throttle", "broken", script=_BROKEN_THEN_REPAIRED, timeout=60)


_VALID_CUTS = ["after_general_header", "before_paths", "inside_number", "inside_comment"]
_SAVES = ["truncated", "cut_multibyte", "partial_bom", "empty", "header_only", *_VALID_CUTS]


@pytest.mark.parametrize(
    "save",
    [
        *_SAVES, "renamed_user", "non_string_name", "moved_workflows", "moved_vector_store",
        "undecryptable", "encryption_not_a_table", "missing_at_open",
    ],
)
@pytest.mark.parametrize("first", ["cli", "settings"])
def test_a_broken_save_while_running_keeps_the_running_config(tmp_path, first, save):
    """Review r2 (g20-r2-F1): an invalid save made while the app runs, such
    as an editor's autosave half-way through an edit, must not empty the
    config cache. Raw-participant reads (``get_user_data_dir``,
    ``get_model_cache_dir``) select the profile from the installed cache, so a
    cold cache made each raise ``RecoveryRequired('config_directory_selection_
    unavailable')``: Console failed to compose and a Console worker then ended
    the app. The re-read is refused, as Diagnostics' Reload refuses an invalid
    file: the running config stays installed, the failure is recorded once
    (one error, one aside copy), and the repair is read when the file next
    changes. Read first by ``load_settings``, the settings rebuild sees the
    save before this window's throttled check, and must refuse it too.

    Item 1b: an unfinished save is refused the same way however it ends. Cut
    inside a multi-byte character (or a byte order mark) it raises
    ``UnicodeDecodeError``, not ``TOMLDecodeError``; empty, or holding only
    the template's opening comment, it parses to no settings and installed
    built-in defaults.

    Review r1 (PR #4198): every other way the re-read can end keeps it too. A
    value the session's password cannot decrypt installed built-in defaults;
    a save the load pipeline raises on (a top-level ``encryption = 5``)
    emptied the cache; a save by unlink and create, read between the two,
    wrote and installed the default template mid-run. The first two are
    refused like a parse failure; a missing file is never created mid-run
    and is read once it is back, as a file still being written is."""
    script = _BROKEN_SAVE_WHILE_RUNNING.replace("<<FIRST>>", first).replace("<<SAVE>>", save)
    _run(tmp_path, "throttle", "broken-running", script=script, timeout=60)


@pytest.mark.parametrize("save", [*_VALID_CUTS, "renamed_user"])
def test_a_save_that_moves_the_profile_keeps_an_unbound_profile_where_it_is(tmp_path, save):
    """Code review (Important 1): a save cut where TOML is still valid parses
    (11,586 of 16,978 cuts of the shipped template at every 7th byte, 64 of
    them without ``users_name``), and it can drop ``users_name`` or
    ``[paths] data_dir``. Installed, it moved the
    running profile: a bound profile refused every later ``get_user_data_dir``
    with ``config_directory_selection_changed``, and an unbound one silently
    moved its data to ``default_user`` and made a stray ``chat_dicts`` tree.
    The bound case is above; this is the same save without a profile binding.
    A deliberate rename is refused too: profile and storage changes apply on
    next launch, as Settings says for its own storage paths."""
    script = (
        _BROKEN_SAVE_WHILE_RUNNING.replace("<<FIRST>>", "cli")
        .replace("<<SAVE>>", save)
        .replace("bind_profile(root,selected,('profile',),root/'admission')", "")
        .replace("assert str(parent) not in before[0]['roots']", "assert before==[]")
    )
    assert "bind_profile(root" not in script
    _run(tmp_path, "throttle", "broken-unbound", script=script, timeout=60)


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(_SAVED_WHILE_IT_WAS_READ, id="saved_after_a_good_read"),
        pytest.param(_FINISHED_WHILE_IT_FAILED, id="finished_after_a_failed_parse"),
    ],
)
def test_a_save_that_lands_during_a_read_is_read_in_the_next_window(tmp_path, case):
    """Review r2 (g20-r2-A): the stamp describes the file as it was before it
    was read. Stamped after the read, a save that landed meanwhile was
    recorded as already read, so the cache kept the earlier content, or kept
    serving the last good config and reporting a failure for a file that had
    since become valid, until some other edit."""
    _run(tmp_path, "throttle", "stamp-race", script=case, timeout=60)


@pytest.mark.parametrize(
    "start",
    [
        pytest.param("""good.replace('edited="fixture"', 'edited="edited-in-place"')""", id="a_good_save"),
        pytest.param("""good.replace('[general]', '[general')""", id="a_broken_save"),
    ],
)
def test_a_file_still_being_written_is_read_once_it_holds_still(tmp_path, start):
    """Code review (Important 1b): an external edit's re-read stats the file
    again after reading it. If the stamp moved, the editor is still writing:
    nothing is installed or recorded (not even a parse failure), the stamp is
    left, and the rest of the window reads nothing; the next window reads the
    save once it holds still. This adds one stat to a re-read only."""
    script = _SAVED_WHILE_IT_WAS_PARSED.replace("<<START>>", start)
    _run(tmp_path, "throttle", "unsettled", script=script, timeout=60)


def test_readers_queued_on_one_edit_read_it_once(tmp_path):
    """Code review (Minor 2): readers that saw the same edit in one window
    queue on the config lock. Each used to re-read, re-parse and re-install
    the file the first one had already read (one install each, which ends a
    Console cold-read episode each time); a queued reader now finds the stamp
    already matches the file and takes the installed config."""
    _run(tmp_path, "throttle", "queued", script=_QUEUED_READERS, timeout=60)
    log = (tmp_path / "restart-output.log").read_text(encoding="utf-8")
    print(next(line for line in log.splitlines() if line.startswith("results=")))


@pytest.mark.parametrize(
    "error",
    [
        pytest.param("PermissionError(13, 'Permission denied')", id="permission"),
        pytest.param("NotADirectoryError(20, 'Not a directory')", id="not_a_directory"),
    ],
)
def test_a_selection_that_cannot_be_looked_at_is_refused(tmp_path, error):
    """Code review re-review (item 2): working out where the edited config
    keeps its data can raise OSError, not only ValueError. For example, the
    default data folder's ``os.lstat`` can fail, or a custom database path
    can hold a symlink loop. Uncaught, that fell to the generic
    ``except Exception`` and emptied the cache (the F1 crash route); it is
    refused like a profile move."""
    script = _SELECTION_UNREADABLE.replace("<<ERROR>>", error)
    _run(tmp_path, "throttle", "unreadable-selection", script=script, timeout=60)


def test_an_in_app_save_is_not_read_back_as_an_external_edit(tmp_path, monkeypatch):
    """The settings posture now includes mtime and size, and the app's own
    write changes both: the write must leave a posture and a bootstrap stamp
    that describe the written file, so no read after it rebuilds again."""
    target = tmp_path / "config.toml"
    target.write_text('[general]\nusers_name = "fixture"\n', encoding="utf-8")
    config = select_config_source(monkeypatch, target)
    config.load_settings(force_reload=True)

    assert config.save_setting_to_cli_config("general", "users_name", "saved-in-app")
    after_save = config.load_settings()
    assert after_save["general"]["users_name"] == "saved-in-app"
    installed = config._CONFIG_CACHE

    rebuilds = []
    real_rebuild = config._load_settings_uncached

    def counted_rebuild(*args, **kwargs):
        rebuilds.append(kwargs)
        return real_rebuild(*args, **kwargs)

    monkeypatch.setattr(config, "_load_settings_uncached", counted_rebuild)
    config._CONFIG_STAT_CHECKED_MONOTONIC = 0.0  # the throttle window has passed
    for _ in range(3):
        assert config.load_settings() is after_save
        assert config.get_cli_setting("general", "users_name") == "saved-in-app"

    assert rebuilds == []
    assert config._CONFIG_CACHE is installed


def test_reads_that_find_nothing_changed_do_no_more_file_io(tmp_path):
    """TASK-34943 AC#5 and TASK-34700 AC#3: per warm ``get_cli_setting`` (inside
    a window and the first after it) and per warm ``load_settings``, the same
    number of ``os.stat``/``os.lstat`` calls as before the fix."""
    _run(tmp_path, "throttle", "stat-count", script=_NO_NEW_STATS, timeout=60)
    log = (tmp_path / "restart-output.log").read_text(encoding="utf-8")
    print(next(line for line in log.splitlines() if line.startswith("stat_counts")))
