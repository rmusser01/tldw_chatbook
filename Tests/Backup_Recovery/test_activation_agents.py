"""Installed agent effects require local review of their actual restored sources."""

import pytest

from Tests.Backup_Recovery.test_home_citation_retirement import _run
from Tests.Backup_Recovery.test_mcp_recovery_review import _SETUP as _MCP_SETUP

_SCRIPT = r"""
import os, sys, types
from pathlib import Path
from Tests.network_guard import install, blocked_attempts
install()
sys.modules.setdefault('parakeet_mlx', types.ModuleType('parakeet_mlx'))
route, state = sys.argv[1:]
selector = Path(os.environ['TLDW_CONFIG_PATH'])
base = selector.parent.parent
selector.write_text('[general]\nusers_name="test"\n[paths]\ndata_dir="' + str(base/'data') + '"\n[agents]\nmax_live_subagents=1\n')
selector.chmod(0o600)
from tldw_chatbook import config
from tldw_chatbook.Backup_Recovery import bootstrap, storage_admission as storage
from tldw_chatbook.Backup_Recovery.activation import ActivationStore, bind_activation
from tldw_chatbook.Backup_Recovery.control_records import admission_authority, register_pending
from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB
from Tests.agent_runs_owner import owned_agent_runs_db
from tldw_chatbook.Agents.agent_service import AgentService
from tldw_chatbook.Agents.agent_models import AgentConfig, AgentDefinition, RUN_DONE
from tldw_chatbook.Agents.tool_catalog import ToolCatalogRegistry
data = config.get_user_data_dir()
db = owned_agent_runs_db(data/'agent_runs.db', client_id='test')
definition = AgentDefinition(name='saved', description='saved definition', instructions='saved')
db.create_agent_definition(definition)
db.close()
root = bootstrap.default_bootstrap_root()
startup = storage._startups.pop((os.getpid(), str(root)), None)
if startup is not None: startup.close()
authority = admission_authority(root)
tokenizers = base/'home'/'.config'/'tldw_cli'/'tokenizers'
tokenizers.mkdir(mode=0o700)
authority.register('profile', (selector.parent, base/'data', tokenizers))
control = base/'operation'
control.mkdir(mode=0o700)
owners = ('config','db.agent_runs','agents.history','db.workspaces','db.chachanotes.primary','mcp.local','mcp.permissions')
if state != 'ordinary':
    register_pending(root, 'restore', ('profile',), control, (selector,))
    with authority.maintenance(('profile',), 2) as session:
        bind_activation(root, 'restore', selector, 'generation', owners, session=session)
    (root/('pending-'+bootstrap._key('restore')+'.json')).unlink()
    activation = ActivationStore(control/'activation')
    for owner in owners:
        if state == 'approved' or (state == 'config_only' and owner == 'config') or (state == 'other_only' and owner != 'db.agent_runs') or (state == 'permission_missing' and owner != 'mcp.permissions'):
            activation.approve('generation', owner)
    if state == 'missing': (activation._generation('generation')/'required.json').unlink()
    if state == 'corrupt': (activation._generation('generation')/'required.json').write_bytes(b'{')
if state == 'shared':
    other = base/'other.toml'
    other.write_text('[general]\n')
    other.chmod(0o600)
    os.environ['TLDW_CONFIG_PATH'] = str(other)
denied = state not in ('ordinary','approved')
effects=[]
def chat(**kwargs):
    effects.append('provider')
    return {'choices':[{'message':{'content':'completed'}}]}
service = AgentService(db, ToolCatalogRegistry(), chat_call=chat)
kwargs = dict(conversation_id='conversation', messages=[{'role':'user','content':'hello'}], config=AgentConfig(model='test', system_prompt=''), api_endpoint='OpenAI')
if route == 'inspection':
    assert db.list_agent_definitions()[0]['name'] == 'saved'
    assert not db.list_runs('conversation')
else:
    try:
        if route == 'bridge':
            from tldw_chatbook.Chat.console_agent_bridge import ConsoleAgentBridge
            from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
            bridge = ConsoleAgentBridge(agent_runs_db=db, store=ConsoleChatStore(), provider_gateway=None)
            bridge.run_reply(conversation_id='conversation', session_id='session', resolution=None, assistant_message_id='reply', model='test', session_system_prompt='', agent_messages=[], should_cancel=lambda:False, resume_provider_continuation=True)
        else:
            run_id, outcome = service.run_turn(**kwargs, resume_provider_continuation=route=='resume')
            if not denied: assert outcome.status == RUN_DONE, outcome
    except PermissionError as exc:
        assert denied and str(exc) == 'agent_activation_required', str(exc)
    else:
        assert not denied, 'inactive agent execution succeeded'
    if denied:
        assert not effects
        assert not db.list_runs('conversation'), 'inactive execution created a run'
    else:
        assert effects == ['provider']
        assert db._thread_local.conn.execute('SELECT 1').fetchone()[0] == 1
db.close()
assert not blocked_attempts()
print('retired and reopened')
"""


@pytest.mark.parametrize("route", ["turn", "resume", "bridge", "inspection"])
def test_restored_agent_execution_is_inert(tmp_path, route):
    _run(tmp_path, route, "inactive", script=_SCRIPT)


@pytest.mark.parametrize(
    "state",
    [
        "ordinary",
        "approved",
        "config_only",
        "other_only",
        "missing",
        "corrupt",
        "shared",
    ],
)
def test_agent_actual_source_requires_paired_owner_review(tmp_path, state):
    _run(tmp_path, "turn", state, script=_SCRIPT)


_WORKERS = (
    _SCRIPT.split("effects=[]")[0]
    + r"""
import threading
from tldw_chatbook.Agents.agent_models import ToolResult, ToolCall, ToolSchema, ToolCatalogEntry, RunBudget
from tldw_chatbook.Agents.agent_service import _call_with_timeout
from tldw_chatbook.Backup_Recovery.admission import AdmissionTimeout
entered = threading.Event()
release = threading.Event()
finished = threading.Event()
threads = []
effect_file = data/'late-effect.txt'
def effect():
    threads.append(threading.current_thread())
    entered.set()
    assert release.wait(10)
    effect_file.write_text('completed after waiter')
    finished.set()
    return ToolResult(ok=True, content='completed')
if route in ('timeout','cancel'):
    result = _call_with_timeout(effect, .2, 'delayed', should_cancel=lambda:route=='cancel')
    assert not result.ok
    assert entered.is_set(), result
    assert not effect_file.exists()
    try:
        with authority.maintenance(('profile',), .04):
            raise AssertionError('timed-out live worker lost native admission')
    except AdmissionTimeout: pass
    pause=storage._begin_local_pause()
    try:
        fresh = _call_with_timeout(lambda: ToolResult(ok=True, content='unexpected'), 2, 'fresh')
        assert not fresh.ok and 'agent_activation_required' in fresh.error
    finally: pause.resume()
    release.set()
    threads[0].join(5)
    assert finished.is_set() and effect_file.read_text() == 'completed after waiter'
    with authority.maintenance(('profile',), 2): pass
else:
    raise AssertionError(route)
db.close()
assert not blocked_attempts()
print('retired and reopened')
"""
)


@pytest.mark.parametrize("route", ["timeout", "cancel"])
def test_agent_native_tool_worker_retains_admission_after_waiter(tmp_path, route):
    _run(tmp_path, route, "approved", script=_WORKERS)


_FLEET = (
    _SCRIPT.split("effects=[]")[0]
    + r"""
import threading, sqlite3, time
from Tests.Agents.test_agent_service import FleetChat, fence
from tldw_chatbook.Agents.fleet_coordinator import FleetCoordinator
# Initialize the module startup owner before isolating the child lease.
from tldw_chatbook.Agents.local_tool_provider import LocalToolProvider
from tldw_chatbook.Backup_Recovery.admission import AdmissionTimeout
from tldw_chatbook.Tools import workspace_file_roots
entered=threading.Event()
release=threading.Event()
settled=threading.Event()
finish_release=threading.Event()
connections=[]
threads=[]
def child_reply():
    threads.append(threading.current_thread())
    entered.set()
    assert release.wait(10)
    return 'child complete'
def parent_reply():
    assert entered.wait(10)
    return 'parent complete'
def on_settled(run_id, status):
    assert db.get_run(run_id)['status'] == RUN_DONE
    connections.append(db._thread_local.conn)
    settled.set()
    assert finish_release.wait(10)
chat=FleetChat([fence('spawn_subagent', {'task':'child'}), parent_reply], {'child':[child_reply]})
service=AgentService(db, ToolCatalogRegistry(), chat_call=chat, fleet_coordinator=FleetCoordinator(max_live=3, clock=time.monotonic), on_child_settled=on_settled)
run_id, outcome=service.run_turn(conversation_id='conversation', messages=[{'role':'user','content':'delegate'}], config=AgentConfig(model='test',system_prompt='', allowed_tools=('spawn_subagent',), native_tools=False), api_endpoint='llama_cpp')
assert outcome.status == RUN_DONE and outcome.subagents_spawned == 1, outcome
db.close()
registry=workspace_file_roots._default_registry_instance
if registry is not None: registry.db.close()
startup=storage._startups.pop((os.getpid(), str(root)), None)
if startup is not None: startup.close()
release.set()
assert settled.wait(10)
try:
    with authority.maintenance(('profile',), .04):
        raise AssertionError('child released admission before terminal callback finished')
except AdmissionTimeout: pass
finish_release.set()
threads[0].join(5)
assert not threads[0].is_alive()
for connection in connections:
    try: sqlite3.Connection.in_transaction.__get__(connection)
    except sqlite3.ProgrammingError as exc: assert 'closed' in str(exc)
    else: raise AssertionError('completed child retained native AgentRunsDB connection')
with authority.maintenance(('profile',),2): pass
assert db.get_run(run_id)['status'] == RUN_DONE
assert any(row['status']==RUN_DONE and row['agent_kind']=='subagent' for row in db.list_runs('conversation'))
db.close()
assert not blocked_attempts()
print('retired and reopened')
"""
)


def test_fleet_child_retains_scope_through_terminal_persistence_and_retires_native_db(
    tmp_path,
):
    _run(tmp_path, "fleet", "approved", script=_FLEET)


_BRIDGE = (
    _SCRIPT.split("effects=[]")[0]
    + r"""
import threading
from Tests.Chat.test_console_agent_bridge import _bridge_with_gateway, _run as run_bridge, _ChunkGateway
from tldw_chatbook.Chat import console_agent_bridge as bridge_module
from tldw_chatbook.Tools import workspace_file_roots
from tldw_chatbook.Backup_Recovery.admission import AdmissionTimeout
entered=threading.Event()
release=threading.Event()
threads=[]
effect_file=data/'late-provider.txt'
class Gateway:
    async def stream_chat(self, resolution, messages, **kwargs):
        threads.append(threading.current_thread())
        entered.set()
        assert release.wait(10)
        effect_file.write_text('provider completed')
        yield 'late answer'
gateway = _ChunkGateway([['answer']]) if route == 'bridge_positive' else Gateway()
bridge, bridge_db, chat_store, session, aid = _bridge_with_gateway(data/'bridge', gateway)
if route == 'bridge_timeout':
    bridge_module._CHAT_CALL_TIMEOUT_SECONDS=.2
    bridge_module._LOOP_THREAD_JOIN_SECONDS=.04
outcome=run_bridge(bridge,chat_store,session,aid)
# The controller owns these caller-thread connections; close explicitly here
# to isolate the native provider's admitted lifetime from that separate owner.
bridge_db.close()
registry=workspace_file_roots._default_registry_instance
if registry is not None: registry.db.close()
startup=storage._startups.pop((os.getpid(), str(root)), None)
if startup is not None: startup.close()
if route == 'bridge_positive':
    assert outcome.status == RUN_DONE and outcome.final_text == 'answer', outcome
else:
    assert outcome.status == 'error' and entered.is_set(), outcome
    assert not effect_file.exists()
    try:
        with authority.maintenance(('profile',), .04):
            raise AssertionError('live Console provider lost admission after timeout')
    except AdmissionTimeout: pass
    release.set()
    threads[0].join(5)
    assert not threads[0].is_alive() and effect_file.read_text() == 'provider completed'
with authority.maintenance(('profile',), 2): pass
assert not blocked_attempts()
print('retired and reopened')
"""
)


@pytest.mark.parametrize("route", ["bridge_positive", "bridge_timeout"])
def test_console_provider_scope_lasts_until_actual_completion(tmp_path, route):
    _run(tmp_path, route, "approved", script=_BRIDGE)


_PERMISSION = (
    _MCP_SETUP.replace(
        "('config','mcp.local','mcp.permissions','mcp.context','mcp.targets')",
        "('config','mcp.local','mcp.permissions','mcp.context','mcp.targets',"
        "'db.agent_runs','agents.history','db.workspaces','db.chachanotes.primary')",
    )
    + r"""
from Tests.Chat.test_console_agent_bridge import _bridge_with_gateway, _run as run_bridge, _ChunkGateway
from tldw_chatbook.Agents.builtin_tool_gate import BuiltinToolGate
for owner in ('config','db.agent_runs','agents.history','db.workspaces','db.chachanotes.primary'):
 activation.approve(witness['generation'],owner)
plane=plane()
assert plane.permission_store.get_global_default()=='ask'
gate=BuiltinToolGate(plane)
gateway = _ChunkGateway([['answer']])
bridge, bridge_db, chat_store, session, aid = _bridge_with_gateway(user/'bridge', gateway)
try: run_bridge(bridge,chat_store,session,aid,builtin_gate=gate)
except PermissionError as exc: assert str(exc) == 'agent_activation_required'
else: raise AssertionError('unreviewed imported tool permissions activated Console agent')
assert not bridge_db.list_runs('conv-1') and not gateway.messages_seen
assert all((user/name).read_bytes()==value for name,value in history.items())
# The exact current MCP review, after the other owners are approved, reopens it.
plane.approve_recovery_review(plane.capture_recovery_review())
from tldw_chatbook.Agents.activation import execution, _permission_sources
with execution(bridge,sources=_permission_sources(gate)):
 assert not gateway.messages_seen
assert all((user/name).read_bytes()==value for name,value in history.items())
bridge_db.close()
assert not blocked_attempts()
print('retired and reopened')
"""
)


def test_console_imported_permissions_do_not_activate_agent(tmp_path):
    _run(tmp_path, "bridge", "permission_missing", script=_PERMISSION)


_ADMISSION = (
    _SCRIPT.split("effects=[]")[0]
    + r"""
import asyncio, threading
from tldw_chatbook.Agents.activation import execution
effects=[]
def chat(**kwargs):
    effects.append('provider')
    return {'choices':[{'message':{'content':'answer'}}]}
service=AgentService(db, ToolCatalogRegistry(), chat_call=chat)
def invoke():
    return service.run_turn(conversation_id='conversation', messages=[], config=AgentConfig(model='test',system_prompt=''), api_endpoint='llama_cpp')
if route == 'generation':
    register_pending(root,'restore-again',('profile',),control,(selector,))
    with authority.maintenance(('profile',),2) as session:
        bind_activation(root,'restore-again',selector,'generation-2',owners,session=session)
    (root/('pending-'+bootstrap._key('restore-again')+'.json')).unlink()
    try: invoke()
    except PermissionError: pass
    else: raise AssertionError('old generation approval enabled a new agent')
elif route == 'pause':
    pause=storage._begin_local_pause()
    try:
        try: invoke()
        except PermissionError: pass
        else: raise AssertionError('paused process accepted fresh agent intake')
    finally: pause.resume()
elif route == 'copied':
    async def probe():
        with execution(service):
            try: await asyncio.to_thread(invoke)
            except PermissionError: pass
            else: raise AssertionError('copied thread borrowed agent scope')
    asyncio.run(probe())
else: raise AssertionError(route)
assert not effects and not db.list_runs('conversation')
db.close()
assert not blocked_attempts()
print('retired and reopened')
"""
)


@pytest.mark.parametrize("route", ["generation", "pause", "copied"])
def test_agent_fresh_intake_needs_current_native_admission(tmp_path, route):
    _run(tmp_path, route, "approved", script=_ADMISSION)


_TOOL_DB = (
    _SCRIPT.split("effects=[]")[0]
    + r"""
import threading, sqlite3
from tldw_chatbook.Agents.agent_service import _call_with_timeout
from tldw_chatbook.Agents.agent_models import ToolResult
from tldw_chatbook.Tools import workspace_file_roots
from tldw_chatbook.Backup_Recovery.admission import AdmissionTimeout
registry=workspace_file_roots._registry_factory()
registry.db.close()
service=AgentService(db, ToolCatalogRegistry(), chat_call=lambda **kwargs: None)
entered=threading.Event()
release=threading.Event()
connections=[]
threads=[]
def effect():
    db.list_agent_definitions()
    registry.get_active_workspace()
    connections.extend([db._thread_local.conn, registry.db._thread_local.conn])
    threads.append(threading.current_thread())
    entered.set()
    assert release.wait(10)
    return ToolResult(ok=True, content='complete')
result=_call_with_timeout(effect, .5, 'database-tool', execution_owner=service)
assert not result.ok and entered.is_set()
startup=storage._startups.pop((os.getpid(), str(root)), None)
if startup is not None: startup.close()
try:
    with authority.maintenance(('profile',), .04): raise AssertionError('live tool lost admission')
except AdmissionTimeout: pass
release.set()
threads[0].join(5)
assert not threads[0].is_alive()
for connection in connections:
    try: sqlite3.Connection.in_transaction.__get__(connection)
    except sqlite3.ProgrammingError as exc: assert 'closed' in str(exc)
    else: raise AssertionError('completed tool kept its new native connection')
with authority.maintenance(('profile',),2): pass
assert not blocked_attempts()
print('retired and reopened')
"""
)


def test_tool_worker_retires_its_new_agent_and_workspace_connections(tmp_path):
    _run(tmp_path, "tool_db", "approved", script=_TOOL_DB)


_CHILD_PAUSE = (
    _SCRIPT.split("effects=[]")[0]
    + r"""
import threading, time
from Tests.Agents.test_agent_service import FleetChat, fence
from tldw_chatbook.Agents.fleet_coordinator import FleetCoordinator
chat=FleetChat([fence('spawn_subagent', {'task':'child'}), 'parent complete'], {'child':['forbidden']}, allow_unconsumed=True)
service=AgentService(db, ToolCatalogRegistry(), chat_call=chat, fleet_coordinator=FleetCoordinator(max_live=3, clock=time.monotonic))
original_start=threading.Thread.start
def start(thread):
    if not thread.name.startswith('fleet-'): return original_start(thread)
    pause=storage._begin_local_pause()
    try:
        original_start(thread)
        thread.join(5)
        assert not thread.is_alive()
    finally: pause.resume()
threading.Thread.start=start
run_id, outcome=service.run_turn(conversation_id='conversation', messages=[{'role':'user','content':'delegate'}], config=AgentConfig(model='test',system_prompt='', allowed_tools=('spawn_subagent',), native_tools=False), api_endpoint='llama_cpp')
assert outcome.status == RUN_DONE, outcome
assert not chat.child_calls
handles=service.fleet_snapshot()
assert len(handles)==1 and handles[0].status=='error' and 'agent_activation_required' in handles[0].error, handles
rows=db.list_runs('conversation')
assert len(rows)==2, rows
child=next(row for row in rows if row['id']==handles[0].run_id)
assert child['status']=='error', child
db.close()
assert not blocked_attempts()
print('retired and reopened')
"""
)


def test_paused_child_intake_settles_precreated_run_without_execution(tmp_path):
    _run(tmp_path, "child_pause", "approved", script=_CHILD_PAUSE)


_BRIDGE_WORKER = (
    _SCRIPT.split("effects=[]")[0]
    + r"""
import threading, sqlite3
from Tests.Chat.test_console_agent_bridge import _bridge_with_gateway, _run as run_bridge, _ChunkGateway
from tldw_chatbook.Agents.activation import worker_guard
from tldw_chatbook.Tools import workspace_file_roots
bridge, bridge_db, chat_store, session, aid = _bridge_with_gateway(data/'bridge', _ChunkGateway([['answer']]))
registry=workspace_file_roots._registry_factory()
# The factory keeps no handle of its own (TASK-46524): the caller opens one.
caller_connections=[bridge_db._thread_local.conn, registry.db._held_connection()]
worker_connections=[]
outcomes=[]
def reply():
    outcomes.append(run_bridge(bridge,chat_store,session,aid))
    # Exercise both owners explicitly; the reply may already retire its own handle.
    worker_connections.extend([bridge_db._held_connection(), registry.db._held_connection()])
thread=threading.Thread(target=worker_guard(bridge)(reply))
thread.start()
thread.join(20)
assert not thread.is_alive()
assert len(outcomes)==1 and outcomes[0].status==RUN_DONE, outcomes
assert len(worker_connections)==2
for connection in worker_connections:
    try: sqlite3.Connection.in_transaction.__get__(connection)
    except sqlite3.ProgrammingError as exc: assert 'closed' in str(exc)
    else: raise AssertionError('finished Bridge worker retained its native connection')
for connection in caller_connections:
    assert connection.execute('SELECT 1').fetchone()[0] == 1
bridge_db.close()
registry.db.close()
startup=storage._startups.pop((os.getpid(), str(root)), None)
if startup is not None: startup.close()
with authority.maintenance(('profile',),2): pass
assert not blocked_attempts()
print('retired and reopened')
"""
)


def test_bridge_worker_retires_only_its_new_native_connections(tmp_path):
    _run(tmp_path, "bridge_worker", "approved", script=_BRIDGE_WORKER)


_EXPLICIT_LOG_ROOT = (
    _SCRIPT.split("effects=[]")[0]
    + r"""
from tldw_chatbook.Agents import run_log
from types import MethodType
local_root = data/'explicit-history'
local_root.mkdir()
selected = []
def global_root():
    selected.append(True)
    return data/'global-history'
run_log.resolve_log_root = global_root
writer_type = run_log.RunLogWriter
if route == 'subclass':
    class CustomWriter(run_log.RunLogWriter):
        pass
    writer_type = CustomWriter
writer = writer_type(root=local_root)
if route == 'shadow':
    original = writer.bind
    def custom_bind(self, run_id):
        return original(run_id)
    writer.bind = MethodType(custom_bind, writer)
if route == 'defaults':
    run_log.RunLogWriter.bind.__defaults__ = ()
if route == 'getattribute':
    def custom_getattribute(self, name):
        return object.__getattribute__(self, name)
    run_log.RunLogWriter.__getattribute__ = custom_getattribute
effects = []
def chat(**kwargs):
    effects.append('provider')
    return {'choices':[{'message':{'content':'completed'}}]}
service = AgentService(db, ToolCatalogRegistry(), chat_call=chat,
    run_log_writer=None if route in ('implicit', 'stale_public') else writer)
if route == 'stale_public':
    service.run_log_writer = writer
from tldw_chatbook.Agents import activation as agent_activation
scopes = []
at_entry = []
def observe_entry(frame, event, arg):
    if event != 'call': return
    if (frame.f_code is agent_activation.execution.__code__
            and frame.f_back.f_code is AgentService.run_turn.__code__): scopes.append(True)
    if frame.f_code is AgentService.run_turn.__wrapped__.__code__: at_entry.append(len(scopes))
sys.setprofile(observe_entry)
try:
    run_id, outcome = service.run_turn(conversation_id='conversation',
        messages=[{'role':'user','content':'hello'}],
        config=AgentConfig(model='test', system_prompt=''), api_endpoint='OpenAI')
    assert outcome.status == RUN_DONE and effects == ['provider']
    if route == 'stock': assert at_entry == [1], at_entry
    assert bool(selected) is (route != 'stock'), selected
    assert service.run_log_writer.log_dir.is_dir()
    if route == 'stale_public':
        assert service.run_log_writer is not writer
finally:
    sys.setprofile(None)
    db.close()
assert not blocked_attempts()
print('retired and reopened')
"""
)


@pytest.mark.parametrize(
    "route",
    [
        "stock",
        "implicit",
        "stale_public",
        "subclass",
        "shadow",
        "defaults",
        "getattribute",
    ],
)
def test_run_entry_admits_only_the_actual_stock_explicit_writer(tmp_path, route):
    _run(tmp_path, route, "ordinary", script=_EXPLICIT_LOG_ROOT)


_LAZY_SAVED_HISTORY = (
    _SCRIPT.split("effects=[]")[0]
    + r"""
import threading
from tldw_chatbook.Agents import agent_service as agents, run_log, run_log_search
from tldw_chatbook.Backup_Recovery.admission import AdmissionTimeout
history = (data if route == 'history' else base)/'saved-history'
history.mkdir()
history_selector = history/'other.toml'
history_selector.write_text('[general]\nusers_name="history"\n')
history_selector.chmod(0o600)
if route != 'history': authority.register('saved-history', (history,))
older = db.create_run(conversation_id='conversation', agent_kind='primary')
db.set_status(older, 'done', result='done')
prior = run_log.RunLogWriter(root=history)
prior.bind(older)
prior.append(run_id=older, kind='primary', type='model', content='HISTORY_MARKER')
prior.close()
history_control = base/'history-operation'
history_control.mkdir(mode=0o700)
if route != 'history':
    register_pending(root, 'history-restore', ('saved-history',), history_control, (history_selector,))
    with authority.maintenance(('saved-history',), 2) as session:
        bind_activation(root, 'history-restore', history_selector, 'history-generation',
            ('config','agents.history'), session=session)
    (root/('pending-'+bootstrap._key('history-restore')+'.json')).unlink()
    activation = ActivationStore(history_control/'activation')
    activation.approve('history-generation', 'config')
selections = []
def global_root():
    selections.append(True)
    return (data/'ordinary-history' if route == 'writer_denied' else
        history if len(selections) == 1 else data/'wrong-root')
run_log.resolve_log_root = global_root
writer = run_log.RunLogWriter(root=history if route == 'writer_denied' else data/'live-history')
captured = {}
original_loop = agents.run_agent_loop
def observe_loop(config, messages, active, deps):
    captured['search'] = deps.search_run_log
    return original_loop(config, messages, active, deps)
agents.run_agent_loop = observe_loop
effects = []
def chat(**kwargs):
    effects.append('provider')
    return {'choices':[{'message':{'content':'completed'}}]}
service = AgentService(db, ToolCatalogRegistry(), chat_call=chat, run_log_writer=writer)
try:
    if route == 'writer_denied':
        try:
            service.run_turn(conversation_id='conversation', messages=[{'role':'user','content':'hi'}],
                config=AgentConfig(model='test', system_prompt=''), api_endpoint='OpenAI')
        except PermissionError as error:
            assert str(error) == 'agent_activation_required'
        else:
            raise AssertionError('unreviewed explicit writer reached provider')
        assert not effects and writer.log_dir is None
    else:
        service.run_turn(conversation_id='conversation', messages=[{'role':'user','content':'hi'}],
            config=AgentConfig(model='test', system_prompt=''), api_endpoint='OpenAI')
        assert effects == ['provider'] and not selections
        observed = []
        resolver_code = run_log.resolve_existing_log_dir.__code__
        loader_code = run_log_search.load_records.__code__
        def observe(frame, event, arg):
            if event != 'call': return
            if frame.f_code is resolver_code: observed.append('probe')
            if frame.f_code is loader_code:
                observed.append('load')
                from tldw_chatbook.Agents.activation import _guard
                active = _guard.context.get()
                assert ('agents.history', history) in active.sources
                assert history in active.leases
                blocked = []
                def contender():
                    try:
                        with authority.maintenance(('profile',), .04):
                            blocked.append(False)
                    except AdmissionTimeout:
                        blocked.append(True)
                thread = threading.Thread(target=contender)
                thread.start(); thread.join(3)
                assert not thread.is_alive() and blocked == [True], blocked
        sys.setprofile(observe)
        try:
            if route == 'history_denied':
                refused = captured['search']({'scope':'conversation','contains':'HISTORY_MARKER'})
                assert not refused.ok and 'agent_activation_required' in refused.error
                assert not observed and len(selections) == 1
                # Owner review cannot enroll an unbound profile in a foreign source.
                activation.approve('history-generation', 'agents.history')
                selections.clear()
                refused = captured['search']({'scope':'conversation','contains':'HISTORY_MARKER'})
                assert not refused.ok and 'agent_activation_required' in refused.error
                assert not observed and len(selections) == 1
            else:
                found = captured['search']({'scope':'conversation','contains':'HISTORY_MARKER'})
                assert found.ok and 'HISTORY_MARKER' in found.content, (found, observed)
                assert observed.count('probe') == 1 and observed.count('load') == 2, observed
                assert len(selections) == 1, 'canonical reader reselected an unadmitted root'
        finally:
            sys.setprofile(None)
        db.close()
        with authority.maintenance(('profile' if route == 'history' else 'saved-history',), 2): pass
finally:
    db.close()
assert not blocked_attempts()
print('retired and reopened')
"""
)


@pytest.mark.parametrize("route", ["history", "history_denied", "writer_denied"])
def test_saved_history_is_admitted_at_its_real_read_boundary(tmp_path, route):
    _run(
        tmp_path,
        route,
        "approved" if route == "history" else "ordinary",
        script=_LAZY_SAVED_HISTORY,
    )


_HISTORY_READER_ABI = (
    _SCRIPT.split("effects=[]")[0]
    + r"""
from tldw_chatbook.Agents import agent_service as agents, run_log
history = data/'reader-history'
older = db.create_run(conversation_id='conversation', agent_kind='primary')
db.set_status(older, 'done', result='done')
prior = run_log.RunLogWriter(root=history)
prior.bind(older)
prior.append(run_id=older, kind='primary', type='model', content='READER_MARKER')
prior.close()
selected = []
def global_root():
    selected.append(True)
    return None if route in ('none', 'custom_none', 'equal_default') else history
run_log.resolve_log_root = global_root
calls = []
def custom_reader(run_id):
    calls.append(run_id)
    return prior.log_dir
if route.startswith('custom'):
    run_log.resolve_existing_log_dir = custom_reader
elif route == 'code':
    run_log._reader_calls = calls
    run_log._reader_directory = prior.log_dir
    def changed(run_id):
        _reader_calls.append(run_id)
        return _reader_directory
    run_log.resolve_existing_log_dir.__code__ = changed.__code__
elif route == 'equal_default':
    class EqualDefault:
        def __eq__(self, other):
            raise AssertionError('qualification executed custom equality')
    run_log.resolve_existing_log_dir.__kwdefaults__['root'] = EqualDefault()
    # The ordinary one-argument call must retain the changed root default.
    # That value is intentionally not a path, producing the existing clean error.
captured = {}
original_loop = agents.run_agent_loop
def observe_loop(config, messages, active, deps):
    captured['search'] = deps.search_run_log
    return original_loop(config, messages, active, deps)
agents.run_agent_loop = observe_loop
service = AgentService(db, ToolCatalogRegistry(),
    run_log_writer=run_log.RunLogWriter(root=data/'live-history'),
    chat_call=lambda **kwargs: {'choices':[{'message':{'content':'completed'}}]})
try:
    service.run_turn(conversation_id='conversation', messages=[{'role':'user','content':'hi'}],
        config=AgentConfig(model='test', system_prompt=''), api_endpoint='OpenAI')
    assert not selected
    result = captured['search']({'scope':'conversation','contains':'READER_MARKER'})
    assert len(selected) == 1, 'saved history was reselected inside one search'
    if route == 'none':
        assert result.ok and 'READER_MARKER' not in result.content
    elif route == 'equal_default':
        assert not result.ok and result.error.startswith('Invalid search arguments:'), result
    else:
        assert result.ok and 'READER_MARKER' in result.content, result
        if route in ('custom', 'custom_none', 'code'): assert calls == [older], calls
finally:
    db.close()
assert not blocked_attempts()
print('retired and reopened')
"""
)


@pytest.mark.parametrize(
    "route", ["stock", "none", "custom", "custom_none", "code", "equal_default"]
)
def test_saved_history_reader_preserves_root_and_custom_call_contracts(tmp_path, route):
    _run(tmp_path, route, "ordinary", script=_HISTORY_READER_ABI)


_PASSIVE_WRITER_SOURCE = (
    _SCRIPT.split("effects=[]")[0]
    + r"""
from types import ModuleType
from tldw_chatbook.Agents import activation as agent_activation, run_log
writer = run_log.RunLogWriter(root=data/'explicit-history')
service = AgentService(db, ToolCatalogRegistry(), run_log_writer=writer)
key = 'tldw_chatbook.Agents.run_log'
source = sys.modules[key]
record = vars(source)['_RUN_LOG_PATH_WRITER_ORIGINAL']
effects = []
class CustomModule(ModuleType):
    def __getattribute__(self, name):
        effects.append('module callback')
        raise AssertionError('custom module inspected before admission')
class CustomMeta(type):
    def __getattribute__(self, name):
        effects.append('metaclass callback')
        raise AssertionError('custom metaclass inspected before admission')
class CustomWriter(metaclass=CustomMeta): pass
try:
    del sys.modules[key]
    assert agent_activation._explicit_writer_root(service) is None
    assert key not in sys.modules, 'qualification imported a missing source'
    sys.modules[key] = CustomModule(key)
    assert agent_activation._explicit_writer_root(service) is None
    sys.modules[key] = source
    del vars(source)['_RUN_LOG_PATH_WRITER_ORIGINAL']
    assert agent_activation._explicit_writer_root(service) is None
    vars(source)['_RUN_LOG_PATH_WRITER_ORIGINAL'] = (CustomWriter, record[1])
    assert agent_activation._explicit_writer_root(service) is None
    vars(source)['_RUN_LOG_PATH_WRITER_ORIGINAL'] = (record[0], ())
    assert agent_activation._explicit_writer_root(service) is None
    assert not effects, effects
finally:
    sys.modules[key] = source
    vars(source)['_RUN_LOG_PATH_WRITER_ORIGINAL'] = record
    db.close()
assert not blocked_attempts()
print('retired and reopened')
"""
)


def test_explicit_writer_source_observation_has_no_pre_admission_callbacks(tmp_path):
    _run(tmp_path, "passive_source", "ordinary", script=_PASSIVE_WRITER_SOURCE)


_NATIVE_GUARD_RETIREMENT = (
    _SCRIPT.split("effects=[]")[0].replace(
        "data = config.get_user_data_dir()\n",
        "from tldw_chatbook.Tools import workspace_file_roots\n"
        "registry = workspace_file_roots._registry_factory()\n"
        "registry.db.close()\n"
        "data = config.get_user_data_dir()\n",
        1,
    )
    + r"""
import asyncio, threading, sqlite3
from tldw_chatbook.Agents.activation import execution, worker_guard
from tldw_chatbook.DB.private_sqlite import _ordinary_connections
service = AgentService(db, ToolCatalogRegistry(), chat_call=lambda **kwargs: None)
with execution(service):
    databases = (db, registry.db)
    main_connections = [database._held_connection() for database in databases]
    primary = asyncio.CancelledError('original worker cancellation') if route in {'body-cancel', 'cancel-only'} else RuntimeError('original worker body failure')
    observations, errors = [], []

    def opened(connection):
        try: sqlite3.Connection.in_transaction.__get__(connection)
        except sqlite3.ProgrammingError: return False
        return True

    def worker():
        before, acquired, leases, bindings = [], [], [], []
        with execution(service):
            try:
                if route in {'borrowed', 'stale', 'replacement'}:
                    before = [database._held_connection() for database in databases]
                    if route == 'stale':
                        for connection in before:
                            connection.close()  # Native close leaves only a closed TLS cache.
                def body():
                    if route == 'replacement':
                        for database in databases:
                            database.close()
                    db.list_agent_definitions()
                    registry.get_active_workspace()
                    acquired[:] = [database._thread_local.conn for database in databases]
                    leases[:] = [_ordinary_connections[connection] for connection in acquired]
                    fault = 0 if route == 'all-closers' else 1
                    if route in {'all-closers', 'body-error', 'body-cancel'}:
                        connection = acquired[fault]
                        bindings.append((connection, 'close' in vars(connection), vars(connection).get('close')))
                        def refuse_close():
                            observations.append('actual-native-close-refused')
                            raise RuntimeError('original native close refused')
                        connection.close = refuse_close
                    if route in {'body-error', 'body-cancel', 'cancel-only'}:
                        raise primary
                    return 'actual metadata read'
                caught = None
                try:
                    result = worker_guard(service)(body)()
                except BaseException as error:
                    caught = error
                if route in {'all-closers', 'body-error', 'body-cancel'}:
                    assert 'actual-native-close-refused' in observations
                    fault = 0 if route == 'all-closers' else 1
                    assert opened(acquired[fault])
                    assert _ordinary_connections.get(acquired[fault]) is leases[fault]
                    assert databases[fault]._connection_quiescence.is_registered(acquired[fault])
                    print('F_GENUINE_NATIVE_WORKER_CLOSE_REFUSAL_' + route, flush=True)
                if route in {'body-error', 'body-cancel'}:
                    assert isinstance(caught, BaseExceptionGroup) and caught is not primary
                    assert caught.exceptions[0] is primary
                    assert len(caught.exceptions) == 2
                    assert opened(acquired[1]) and not opened(acquired[0])
                    assert _ordinary_connections.get(acquired[1]) is leases[1]
                    assert registry.db._connection_quiescence.is_registered(acquired[1])
                elif route == 'cancel-only':
                    assert caught is primary
                    assert all(not opened(connection) for connection in acquired)
                elif route == 'all-closers':
                    assert isinstance(caught, RuntimeError)
                    assert str(caught) == 'native_worker_database_return_unproven'
                    assert opened(acquired[0]) and not opened(acquired[1]), 'one refused closer suppressed another owned close'
                    assert _ordinary_connections.get(acquired[0]) is leases[0]
                else:
                    assert caught is None and result == 'actual metadata read'
                    if route == 'borrowed':
                        assert all(a is b and opened(a) for a, b in zip(acquired, before))
                    else:
                        assert all(not opened(connection) for connection in acquired)
                        assert all(a is not b for a, b in zip(acquired, before))
                observations.append('native-guard-' + route)
            finally:
                for connection, present, binding in bindings:
                    if present: connection.close = binding
                    else: del connection.close
                    assert ('close' in vars(connection)) is present
                    assert not present or vars(connection)['close'] is binding
                # Only the same-thread original native closer retires failed handles.
                for database in databases:
                    database.close()
                assert all(not opened(connection) for connection in acquired + before)
                assert all(connection not in _ordinary_connections for connection in acquired + before)
                assert all(not database._connection_quiescence.is_registered(connection) for database, connection in zip(databases, acquired))

    def run_worker():
        try: worker()
        except BaseException as error: errors.append(error)
    thread = threading.Thread(target=run_worker, name='native-worker-retirement')
    thread.start(); thread.join(20)
    assert not thread.is_alive() and not errors, [type(error).__name__ for error in errors]
    assert 'native-guard-' + route in observations
    assert all(opened(connection) for connection in main_connections), 'worker closed caller-owned handles on another thread'
    for database in databases: database.close()
    assert all(not opened(connection) for connection in main_connections)
    assert not blocked_attempts()
    print('retired and reopened')
"""
)


@pytest.mark.parametrize(
    "mode",
    [
        "borrowed",
        "stale",
        "replacement",
        "all-closers",
        "body-error",
        "body-cancel",
        "cancel-only",
    ],
)
def test_agent_worker_guard_retires_exact_native_handles(tmp_path, mode):
    _run(tmp_path, mode, "ordinary", script=_NATIVE_GUARD_RETIREMENT)
