"""Complete release gates are separate from individual native qualification."""

import json
import os
import subprocess  # nosec B404
import sys
from pathlib import Path, PurePath, PureWindowsPath

import pytest

from Tests.Backup_Recovery.native_package import (
    native_package as native_package,  # noqa: PLC0414 - installed product fixture
)


def _relative_archive_key(root: PurePath, path: PurePath) -> str:
    """Return the portable member key used by the captured file receipt."""
    return path.relative_to(root).as_posix()


def test_complete_capability_requires_every_release_gate():
    from tldw_chatbook.Backup_Recovery.qualification import release_capability

    gates = {
        "helper": True,
        "owner_coverage": True,
        "admission": True,
        "archive": True,
        "native_publish": True,
        "restore": True,
        "product_flow": True,
    }
    assert release_capability(**gates) is True
    for name in gates:
        assert release_capability(**{**gates, name: False}) is False, name


def test_relative_archive_key_normalizes_windows_separators():
    root = PureWindowsPath(r"C:\private\skills")

    assert tuple(
        _relative_archive_key(root, root / "trust" / name)
        for name in ("skill_trust_manifest.json", "generation_marker.json")
    ) == (  # nosec B101
        "trust/skill_trust_manifest.json",
        "trust/generation_marker.json",
    )


_PRIVATE = r"""
import asyncio,json,os,sys,threading
# Fixture files written here (ui_state.toml, ...) are private, as the app's own
# writers make them; capture refuses a group/other-readable config sibling
# (capture_config_source_unsafe, TASK-41116).
os.umask(0o077)
from pathlib import Path
from Tests.Backup_Recovery.test_complete_roundtrip import _relative_archive_key
from Tests.network_guard import install,blocked_attempts
install()
import tldw_chatbook
if os.environ.get('TLDW_TEST_INSTALLED_PACKAGE'):
 assert Path(tldw_chatbook.__file__).resolve()==Path(os.environ['TLDW_TEST_INSTALLED_PACKAGE'])/'tldw_chatbook'/'__init__.py'
for name in ('sounddevice','pyaudio'):sys.modules[name]=None
import keyring
from keyring.backends.null import Keyring
keyring.set_keyring(Keyring())
selector=Path(os.environ['TLDW_CONFIG_PATH'])
fixture=Path(os.environ['ROUNDTRIP_FIXTURE'])
name=selector.parent.name
"""

# B608 below is child-source concatenation; its SQL uses fixed statements.
_SEED = (
    _PRIVATE
    + r"""
from Tests.Backup_Recovery.thread_diagnostics import observe_recovery_failures
stop_failures=observe_recovery_failures(fixture/(name+'-recovery-failures.log'))
from tldw_chatbook.app import TldwCli
from tldw_chatbook.Chat.console_semantic_revision import install_semantic_coordination;install_semantic_coordination()
from tldw_chatbook.Chatbooks.database_paths import get_private_chatbooks_dir
from tldw_chatbook.DB.Library_Ingest_Jobs_DB import LibraryIngestJobsDB
from tldw_chatbook.Library.library_ingest_jobs import LibraryIngestJob,IngestJobState
from tldw_chatbook.config import get_library_ingest_jobs_db_path,get_writing_db_path,get_notifications_db_path
async def main():
 import toml,tomllib
 from tldw_chatbook.config import read_cli_config_serialized,replace_cli_config_serialized,read_cli_config_backup_serialized,get_cli_config_path
 original=read_cli_config_serialized()
 historical=tomllib.loads(original)
 historical['roundtrip_history']={'marker':name+' retained config history','prose':name+' ordinary historical prose'}
 synthetic_secret=name+'-synthetic-history-api-value'
 historical.setdefault('api_settings',{}).setdefault('openai',{})['api_key']=synthetic_secret
 replace_cli_config_serialized(toml.dumps(historical),create_backup=False)
 recorded=read_cli_config_serialized()
 _,backup=replace_cli_config_serialized(original,create_backup=True)
 assert backup==get_cli_config_path().with_suffix('.toml.bak')
 assert read_cli_config_backup_serialized()==recorded and synthetic_secret in recorded
 assert 'roundtrip_history' not in tomllib.loads(read_cli_config_serialized())
 config_history_record={'path':str(backup),'hex':recorded.encode().hex(),'secret':synthetic_secret,'ordinary':historical['roundtrip_history'],'database':historical['database']}
 app=TldwCli()
 try:
  assert app.chachanotes_db.db_path==selector.parent/'custom'/'notes.db'
  assert app.media_db.db_path==selector.parent/'custom'/'media.db'
  assert app.prompts_db.db_path==fixture/'shared'/'prompts.db'
  core=app.chachanotes_db
  note=core.add_note(name+' retained note',name+' native note bytes')
  deleted=core.add_note(name+' deleted note','Retained soft deletion '+name)
  assert core.soft_delete_note(deleted,1)
  conversation=core.add_conversation({'title':name+' conversation'})
  message=core.add_message({'conversation_id':conversation,'sender':'User','content':name+' message bytes'})
  media,_,_=app.media_db.add_media_with_keywords(title=name+' media',media_type='text',content=name+' media bytes',keywords=['retained'])
  prompt,_,_=app.prompts_db.add_prompt(name+' prompt','fixture',name+' details',user_prompt=name+' prompt bytes')
  assert media and prompt
  research=app.local_research_service
  session=research.create_session(title=name+' research',query=name+' research query')
  deleted_session=research.create_session(title=name+' historical research',query='Preserved history')
  assert research.delete_session(deleted_session['id'])
  writing=app.local_writing_service
  assert writing is not None and not writing.is_memory_db and writing.db_path==get_writing_db_path()
  project=writing.create_project(title=name+' writing')
  chapter=writing.create_chapter(project['id'],title=name+' chapter')
  scene=writing.create_scene(chapter['id'],title=name+' scene',content_markdown=name+' original scene')
  version=writing.create_version('scene',scene['id'],label='before edit')
  writing.update_scene(scene['id'],content_markdown=name+' revised scene')
  assert writing.get_scene(scene['id'])['content_markdown']==name+' revised scene'
  assert writing.get_version('scene',scene['id'],version['version_number'])['payload']['content_markdown']==name+' original scene'
  study=app.local_study_service;quiz_service=app.local_quiz_service
  assert study.db is core and quiz_service.db is core
  deck=study.create_deck(name=name+' study',description='Retained local deck')
  card=study.create_flashcard(deck_id=deck['id'],front=name+' question',back=name+' answer',tags=['retained',name],notes=name+' study note')
  assert study.get_deck(deck['id'])['card_count']==1
  assert study.get_flashcard(card['id'])['back']==name+' answer'
  quiz=quiz_service.create_quiz(name=name+' quiz',description='Stored completed quiz')
  question=quiz_service.create_question(quiz['id'],question_type='fill_blank',question_text=name+' retained answer?',correct_answer=name,points=2)
  started=quiz_service.start_attempt(quiz['id'])
  attempt=quiz_service.submit_attempt(started['id'],answers=[{'question_id':question['id'],'user_answer':name}])
  assert attempt['score']==2 and attempt['total_possible']==2 and attempt['completed_at']
  assert attempt['answers'][0]['question_id']==question['id'] and attempt['answers'][0]['is_correct'] is True
  notifications=app.client_notifications_db
  assert not notifications.is_memory_db and Path(notifications.db_path)==get_notifications_db_path()
  notification=notifications.insert_notification(category='study',title=name+' completed quiz',message=name+' durable completion',source_backend='local',source_entity_kind='study_quiz_attempt',source_entity_id=attempt['id'],payload={'quiz_id':quiz['id'],'attempt_id':attempt['id']})
  notification=app.client_notifications_service.update_notification(notification['id'],is_read=True,is_dismissed=True)
  assert notification['is_read'] and notification['is_dismissed']
  assert notification['payload']=={'quiz_id':quiz['id'],'attempt_id':attempt['id']}
  domains=dict(writing=dict(path=str(writing.db_path),project=project['id'],chapter=chapter['id'],scene=scene['id'],version=version['id'],version_number=version['version_number']),study=dict(deck=deck['id'],card=card['id']),quiz=dict(quiz=quiz['id'],question=question['id'],attempt=attempt['id'],completed_at=attempt['completed_at']),notification=dict(path=str(notifications.db_path),id=notification['id'],read_at=notification['read_at'],dismissed_at=notification['dismissed_at']))
  from tldw_chatbook.Chat.prompt_history import PromptHistory,default_prompt_history_path
  from tldw_chatbook.Widgets.emoji_picker import save_recent_emoji,load_recent_emojis
  history=PromptHistory(default_prompt_history_path())
  assert await history.append(name+' retained input')
  emoji='★' if name=='alpha' else '✓'
  save_recent_emoji(emoji)
  assert load_recent_emojis()==[emoji]
  state=selector.parent/'ui_state.toml'
  state.write_text('[sidebar]\nsearch_query='+json.dumps(name+' retained search')+'\n')
  theme=selector.parent/'themes'/(name+'.toml')
  theme.parent.mkdir(mode=0o700,exist_ok=True)
  theme.write_text('[theme]\nname='+json.dumps(name)+'\ndark=true\n[colors]\nbackground="#112233"\n')
  persona_service=app.local_character_persona_service
  persona=persona_service.create_persona_profile({'name':name+' persona','system_prompt':name+' retained persona prompt','is_active':False})
  dictionary_service=app.local_chat_dictionary_service
  dictionary=dictionary_service.create_dictionary({'name':name+' dictionary','description':name+' retained dictionary history'})
  dictionary_version=dictionary_service.get_version(dictionary['id'],dictionary['version'])
  grammar=await app.local_chat_grammars_service.create_grammar(name=name+' grammar',grammar_text='root ::= "'+name+'"')
  feedback=await app.local_feedback_service.submit_feedback(conversation_id=conversation,message_id=message,feedback_type='helpful',helpful=True,user_notes=name+' retained feedback')
  audio_service=app.local_audio_services_service
  # Only the external generator is substituted; history uses the actual owner.
  audio_service.tts_audio_generator=lambda **kwargs:(name+' retained audio bytes').encode()
  audio=await audio_service.create_audio_speech({'input':name+' spoken input','response_format':'wav'})
  await audio_service.update_tts_history_favorite(audio['history_id'],{'favorite':True})
  templates=app.local_rag_admin_service
  template=templates.create_template(name=name+'-retained',description=name+' chunking template',template={'chunking':{'method':'words','config':{'max_size':100}}})
  from tldw_chatbook.Character_Chat import Chat_Dictionary_Lib as dictionaries
  from tldw_chatbook.config import get_user_data_dir
  dictionary_service.add_entry(dictionary['id'],{'pattern':name+'-term','replacement':name+' retained definition'})
  exported=dictionaries.export_dictionary_to_file(core,dictionary['id'])
  assert exported is not None
  exported=Path(exported)
  assert exported.parent==get_user_data_dir()/'chat_dicts'
  assert dictionaries.parse_user_dict_markdown_file(str(exported),str(exported.parent))=={name+'-term':name+' retained definition'}
  from tldw_chatbook.Media_Creation.generation_templates import get_all_templates
  style=get_user_data_dir()/'image_generation_styles'/(name+'-retained.toml')
  style.parent.mkdir(mode=0o700,exist_ok=True)
  style.write_text('name='+json.dumps(name+' retained style')+'\ncategory="Custom"\ndescription='+json.dumps(name+' style description')+'\nbase_prompt='+json.dumps('{{subject}}, '+name+' retained light')+'\nnegative_prompt='+json.dumps(name+' unwanted detail')+'\n')
  loaded_style=get_all_templates(reload=True)[style.stem]
  assert loaded_style.base_prompt=='{{subject}}, '+name+' retained light'
  from tldw_chatbook.Notes.template_store import merge_templates,read_templates
  note_template={'title':name+' template {date}','content':'# '+name+'\nRetained body\n','keywords':name+', recovery','description':name+' template description'}
  template_key=name+'_retained'
  keys,count=merge_templates([(template_key,note_template)])
  assert keys==[template_key] and count==1
  assert read_templates()=={template_key:note_template}
  templates_path=get_cli_config_path().parent/'note_templates.json'
  assert templates_path==selector.parent/'note_templates.json'
  durable_api=dict(persona=persona['id'],dictionary=dictionary['id'],dictionary_revision=dictionary_version['revision'],grammar=grammar['id'],feedback=feedback['feedback_id'],audio=audio['history_id'],template=template['name'])
  durable_files={owner:dict(path=str(path),hex=path.read_bytes().hex()) for owner,path in (('chat.prompt_history',history.path),('ui.emoji_recents',selector.parent/'recent_emojis.json'),('ui.state',state),('ui.themes',theme),('personas',persona_service.persona_store_path),('chat.dictionary_history',dictionary_service.history_store_path),('chat.grammars',app.local_chat_grammars_service.store_path),('feedback',app.local_feedback_service.store_path),('audio.history',audio_service.history_store_path))}
  durable_files.update({owner:dict(path=str(path),hex=path.read_bytes().hex()) for owner,path in (('chat.dictionaries',exported),('generation.styles',style),('notes.templates',templates_path))})
  collections=app.local_library_collections_service
  # Retained legacy collections are read-only in the current application.
  # Seed historical rows directly; restore verification uses its shipped reader.
  collection_id=name+'-legacy-collection';collection_member=name+'-legacy-member'
  with collections.db.transaction() as connection:
   connection.execute('INSERT INTO library_collections (collection_id,name,description,created_at,updated_at) VALUES (?,?,?,?,?)',(collection_id,name+' collection',name+' retained collection','2026-09-12','2026-09-12'))
   connection.execute('INSERT INTO library_collection_items (membership_id,collection_id,source_type,source_id,title,created_at) VALUES (?,?,?,?,?,?)',(collection_member,collection_id,'note',str(note),name+' linked note','2026-09-12'))
  workspaces=app.workspace_registry_service
  workspace=workspaces.create_workspace(workspace_id=name+'-retained-workspace',name=name+' workspace',description=name+' retained workspace')
  workspace_member=workspaces.link_membership(workspace.workspace_id,item_type='note',item_id=str(note),title=name+' linked note')
  subscription=app.subscriptions_db.add_subscription(name=name+' dormant feed',type='rss',source='https://example.invalid/'+name+'.xml',description=name+' retained source',is_active=False,auto_ingest=False,auto_pause_threshold=3)
  schedules=app.scheduling_service
  assert schedules.owner_id=='local'
  reminder=await schedules.create_reminder({'title':name+' disabled reminder','body':name+' retained body','schedule_kind':'one_time','run_at':'2099-01-01T00:00:00+00:00','enabled':False})
  evaluations=app.local_evaluation_service
  evaluation=evaluations.create_evaluation(name=name+' retained evaluation',eval_type='question_answer',eval_spec={'metrics':['accuracy']},description=name+' saved definition',metadata={'fixture':name})
  kanban=app.local_kanban_service
  board=await kanban.create_board({'name':name+' board','client_id':'roundtrip','description':name+' retained board'})
  column=await kanban.create_list(board['id'],{'name':'Backlog','client_id':'roundtrip'})
  card=await kanban.create_card(column['id'],{'title':name+' retained card','description':name+' card bytes','client_id':'roundtrip'})
  import hashlib
  from tldw_chatbook.runtime_policy.server_parity_models import NormalizedEventRecord
  event_payload={'title':name+' retained event'}
  event_hash=hashlib.sha256(json.dumps(event_payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()
  event=NormalizedEventRecord(source_authority='local',server_profile_id=None,stream_name='local_notifications',stream_instance_id='local',event_kind='notification.created',entity_ref={'type':'notification','id':notification['id']},payload_hash=event_hash,event_id=name+'-retained-event',transport_type='local_producer',payload_kind='notification',payload=event_payload)
  recorded_event=app.event_state_repository.record_event_and_advance_processed_cursor(event)
  sync_key=dict(source_authority='local',server_profile_id=None,authenticated_principal_id=None,workspace_scope=workspace.workspace_id)
  sync=app.sync_state_repository.set_sync_profile_state(**sync_key,last_error=name+' retained offline status')
  registries={
   'db.library_collections':dict(path=str(collections.db.db_path),id=collection_id,member=collection_member),
   'db.workspaces':dict(path=str(workspaces.db.db_path),id=workspace.workspace_id,member=workspace_member.membership_id),
   'db.subscriptions':dict(path=str(app.subscriptions_db.db_path),id=subscription),
   'db.scheduled_tasks':dict(path=str(schedules.db.db_path),id=reminder.id,run_at=reminder.run_at.isoformat()),
   'db.evals':dict(path=str(evaluations.db.db_path),id=evaluation),
   'kanban.local':dict(path=str(kanban.db_path),board=board['id'],column=column['id'],card=card['id']),
   'runtime.event_state':dict(path=str(app.event_state_repository.db_path),key=recorded_event.event_key,event_id=event.event_id,hash=event_hash),
   'runtime.sync_state':dict(path=str(app.sync_state_repository.db_path),key=sync_key,updated_at=sync['updated_at']),
  }
  from tldw_chatbook.config import get_user_data_dir
  assert all(Path(value['path']).is_absolute() and Path(value['path']).is_relative_to(get_user_data_dir()) for value in registries.values())
  import hashlib
  from tldw_chatbook.Chatbooks.database_paths import secure_chatbook_directory
  from tldw_chatbook.Chatbooks.chatbook_models import ContentType
  skills=app.local_skills_service;trust=app.local_skill_trust_service
  skill=await skills.create_skill(name=name+'-retained-skill',content='---\nname: '+name+'-retained-skill\ndescription: '+name+' captured skill\n---\n'+name+' retained skill body\n',supporting_files={'references/retained.txt':name+' supporting text\n','scripts/retained.py':"print('inert retained "+name+" script')\n"})
  trust.bootstrap_trust('private-roundtrip-skill-passphrase',salt=b'8'*32)
  trust.grant_script_execution(skill['name'])
  assert trust.script_execution_granted(skill['name'])
  trusted=json.loads(trust.trust_store.manifest_path.read_text())['manifest']
  snapshot=trusted['skills'][skill['name']]['snapshot_id']
  assert (trust.trust_store.snapshots_dir/(snapshot+'.json')).is_file()
  skill_files={path.relative_to(skills.store_dir).as_posix():path.read_bytes().hex() for path in sorted(skills.store_dir.rglob('*')) if path.is_file()}
  books=app.local_chatbook_service
  assert books.registry_path==fixture/'shared'/'tldw_chatbook_chatbooks.json'
  archive=get_private_chatbooks_dir()/(name+'-retained.zip')
  exported_book=await books.export_chatbook({'name':name+' retained book','output_path':str(archive),'content_selections':{ContentType.NOTE:[str(note)]}})
  assert exported_book['success'],exported_book
  book=await books.create_chatbook(name=name+' retained book',file_path=archive,metadata={'profile_label':name})
  book_preview=await books.preview_chatbook(archive)
  assert book_preview['success'],book_preview
  local_content={'skill':{'name':skill['name'],'root':str(skills.store_dir),'files':skill_files,'generation':trusted['generation'],'snapshot':snapshot,'manifest':_relative_archive_key(skills.store_dir,trust.trust_store.manifest_path),'marker':_relative_archive_key(skills.store_dir,trust.trust_store.marker_store.marker_path)},'book':{'record':book,'path':str(archive),'digest':hashlib.sha256(archive.read_bytes()).hexdigest(),'manifest':book_preview['manifest']},'registry':str(books.registry_path)}
  empty=secure_chatbook_directory(get_private_chatbooks_dir()/'retained-empty')
  assert not list(empty.iterdir())
  from tldw_chatbook.Notes.file_notes_replica import FileNotesReplica
  from tldw_chatbook.Utils.paths import get_user_data_dir as file_notes_data_dir
  from contextlib import closing
  import sqlite3
  notes_root=fixture/('notes-input-'+name);notes_root.mkdir(mode=0o700)
  active=notes_root/'linked.md';removed=notes_root/'deleted.md'
  previous=(name+' replica before edit\r\n').encode()
  current=(name+' replicacurrent retained bytes\r\n').encode()
  deleted_bytes=(name+' retained deleted bytes\x00').encode()
  replica=FileNotesReplica(file_notes_data_dir()/'file_notes.sqlite')
  replica_path=replica.db_path
  try:
   active.write_bytes(previous);active.chmod(0o600)
   replica.upsert_file(str(notes_root),active.name,previous,content_hash=hashlib.sha256(previous).hexdigest(),decoded_text=previous.decode(),size=len(previous),mtime_ns=active.stat().st_mtime_ns)
   assert replica.checkpoint(str(notes_root),active.name,previous,content_hash=hashlib.sha256(previous).hexdigest(),session_key=name+'-editor-session')
   active.write_bytes(current)
   replica.upsert_file(str(notes_root),active.name,current,content_hash=hashlib.sha256(current).hexdigest(),decoded_text=current.decode(),size=len(current),mtime_ns=active.stat().st_mtime_ns)
   replica.protect(str(notes_root),active.name)
   removed.write_bytes(deleted_bytes);removed.chmod(0o600)
   replica.upsert_file(str(notes_root),removed.name,deleted_bytes,content_hash=hashlib.sha256(deleted_bytes).hexdigest(),decoded_text=None,size=len(deleted_bytes),mtime_ns=removed.stat().st_mtime_ns)
   removed.unlink()
   assert replica.mark_deleted(str(notes_root),removed.name)
   assert replica.get_bytes(str(notes_root),active.name)==current
   assert replica.get_restore_bytes(str(notes_root),removed.name)==deleted_bytes
   assert replica.list_deleted(str(notes_root))==[removed.name]
   assert replica.is_protected(str(notes_root),active.name)
   active_rows=[list(row) for row in replica.list_active_files(str(notes_root))]
  finally:replica.close()
  version=core.get_note_by_id(note)['version']
  # Seed retained pre-cutover metadata; the current service cannot create legacy bindings.
  with core.transaction() as connection:
   changed=connection.execute('UPDATE notes SET file_path_on_disk=?,relative_file_path_on_disk=?,sync_root_folder=?,is_externally_synced=1,sync_strategy=?,file_extension=?,version=version+1 WHERE id=? AND version=?',(str(active),active.name,str(notes_root),'disk_to_db',active.suffix,note,version))
   assert changed.rowcount==1
  linked=core.get_note_by_id(note)
  assert linked['version']==version+1 and linked['sync_strategy']=='disk_to_db'
  fields=('id','version','file_path_on_disk','relative_file_path_on_disk','sync_root_folder','is_externally_synced','sync_strategy','file_extension')
  with closing(sqlite3.connect(replica_path.as_uri()+'?mode=ro',uri=True)) as database:
   replica_rows={
    'files':database.execute('SELECT root,relative_path,hex(raw_bytes),content_hash,decoded_text,size,mtime_ns,deleted_at FROM files ORDER BY relative_path').fetchall(),
    'revisions':database.execute('SELECT root,relative_path,hex(raw_bytes),content_hash,kind,session_key,created_at FROM revisions ORDER BY relative_path').fetchall(),
    'protected':database.execute('SELECT root,relative_path,is_prefix FROM protected_paths ORDER BY relative_path').fetchall(),
   }
  assert len(replica_rows['files'])==2 and len(replica_rows['revisions'])==1 and len(replica_rows['protected'])==1
  notes_files={'root':str(notes_root),'path':str(replica_path),'source_sha256':hashlib.sha256(replica_path.read_bytes()).hexdigest(),'current':current.hex(),'previous':previous.hex(),'deleted':deleted_bytes.hex(),'active_rows':active_rows,'membership':[linked[field] for field in fields],'rows':replica_rows}
  jobs=LibraryIngestJobsDB(get_library_ingest_jobs_db_path(),'fixture')
  try:
   jobs.upsert_job(LibraryIngestJob('ingest-job-1',str(fixture/(name+'-input.txt')),state=IngestJobState.QUEUED))
  finally:jobs.close()
  (fixture/(name+'-seed.json')).write_text(json.dumps(dict(note=note,deleted=deleted,conversation=conversation,message=message,media=media,prompt=prompt,research=session['id'],deleted_research=deleted_session['id'],empty=str(empty),domains=domains,durable_files=durable_files,durable_api=durable_api,registries=registries,config_history=config_history_record,note_template=note_template,local_content=local_content,notes_files=notes_files)))
  assert not blocked_attempts(),blocked_attempts()
  print('SEEDED',name,flush=True)
 finally:
  await app._shutdown_app_owned_lifecycles()
  await app.tts_service.close();await app.tts_service.wait_closed()
asyncio.run(main())
stop_failures()
"""  # nosec B608
)

# Register only actual rooted paths after both independent seed processes exit.
# Native profile records provide known selectors; installed discovery still owns
# every item and all dependency/completeness decisions.
_BIND = (
    _PRIVATE
    + r"""
from tldw_chatbook.Backup_Recovery import bootstrap
from tldw_chatbook.Backup_Recovery.control_records import admission_authority,bind_profile,UNBOUND_NAMESPACE
from tldw_chatbook.Backup_Recovery.capture_service import preview_capture,_capture_names
root=bootstrap.default_bootstrap_root();authority=admission_authority(root)
authority.register('fixture.shared',(fixture/'shared',))
for label in ('alpha','beta'):
 profile=fixture/label
 authority.register('fixture.'+label,(profile,))
for label in ('alpha','beta'):
 profile=fixture/label
 inventory=preview_capture((profile/'config.toml',),options={'staging_parent':fixture})
 assert inventory.complete,inventory.issues
 names=tuple(key for key in _capture_names(authority,inventory) if key!=UNBOUND_NAMESPACE)
 # As replacement.py binds: inside a 30 s maintenance session over the unbound
 # namespace and the profile's own. Without one, bind_profile gives the
 # unbound namespace 0.1 s, which a loaded host misses
 # (close_unenrolled_clients_and_restart, TASK-41116).
 with authority.maintenance((UNBOUND_NAMESPACE,*names),30) as session:
  bind_profile(root,profile/'config.toml',names,root/'admission',session=session)
assert not blocked_attempts()
print('BOUND_BOTH',flush=True)
"""
)

_RESUME = (
    _PRIVATE
    + r"""
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
seed=json.loads((fixture/(name+'-seed.json')).read_text())
db=CharactersRAGDB(selector.parent/'custom'/'notes.db','fixture-resume')
try:
 assert db.get_note_by_id(seed['note'])['content']==name+' native note bytes'
 resumed=db.add_note('After capture '+name,'Ordinary resumed writer '+name)
 assert db.get_note_by_id(resumed)['content']=='Ordinary resumed writer '+name
 (fixture/(name+'-resumed.json')).write_text(json.dumps({'note':resumed}))
finally:db.close()
assert not blocked_attempts()
print('RESUMED',name,flush=True)
"""
)

# Join two fixed Python programs; SQL below uses fixed text and bound values.
_CAPTURE = "".join(
    (
        _PRIVATE,
        r"""
import hashlib,sqlite3,subprocess,zipfile
from contextlib import closing
from tldw_chatbook.app import TldwCli
from tldw_chatbook.Backup_Recovery.capture_service import preview_capture,capture
from tldw_chatbook.Backup_Recovery.runtime_maintenance import monitor_app
from tldw_chatbook.Backup_Recovery import storage_admission,archive_reader
from tldw_chatbook.Backup_Recovery.archive_writer import write_archive
from tldw_chatbook.Backup_Recovery.owner_registry import install_adapters
from tldw_chatbook.Backup_Recovery.limits import ArchiveLimits
async def main():
 app=TldwCli();monitoring=asyncio.create_task(monitor_app(app))
 # Inside the child's 600 s cap (_run_profile_child); 55 s cancelled a capture
 # that was only slow at load ~100 (TASK-41116).
 cancel=threading.Event();watchdog=asyncio.get_running_loop().call_later(300 if sys.platform=='win32' else 540,cancel.set)
 try:
  selectors=tuple(fixture/label/'config.toml' for label in ('alpha','beta'))
  registry=app.local_chatbook_service.registry_path
  registry_before=registry.read_bytes()
  (fixture/'chatbooks-registry-before.hex').write_text(registry_before.hex())
  options={'staging_parent':fixture}
  explicit=preview_capture(selectors,options=options)
  preview=preview_capture((),options=options)
  assert explicit.scope_digest==preview.scope_digest
  assert {item.path for item in preview.items if item.owner=='config'}==set(selectors)
  owners={adapter.owner_id:[] for adapter in install_adapters()}
  inventory_only={}
  for item in preview.items:
   target=owners if item.owner in owners else inventory_only
   target.setdefault(item.owner,[]).append(item.status)
  (fixture/'owner-accounting.json').write_text(json.dumps({'installed':owners,'inventory_only':inventory_only},sort_keys=True,indent=2))
  assert set(inventory_only)<= {'recovery.control','server.data','sqlite.transient'},inventory_only
  assert all(status=='intentionally_excluded' for states in inventory_only.values() for status in states),inventory_only
  bad=[(item.owner,str(item.path),item.status,item.dependencies) for item in preview.items if item.status not in ('included','included_directory','unused','intentionally_excluded','intentionally_deleted')]
  assert preview.complete,(preview.issues,bad)
  shared=[item for item in preview.items if item.owner=='db.prompts.primary']
  assert len(shared)==2 and shared[0].path==shared[1].path==fixture/'shared'/'prompts.db'
  assert shared[0].shared_group and shared[0].shared_group==shared[1].shared_group
  destination=fixture/'two-profiles.tldw-backup.zip'
  result=await asyncio.to_thread(capture,(),preview.scope_digest,destination,options=options,cancel=cancel)
  async with asyncio.timeout(10):
   while storage_admission._pause is not None or app._backup_runtime_maintenance is not None:await asyncio.sleep(.01)
  assert not destination.exists()
  after=app.chachanotes_db.add_note('After capture alpha','Ordinary resumed writer alpha')
  env=os.environ.copy();env['TLDW_CONFIG_PATH']=str(selectors[1])
  with (fixture/'beta-resume.log').open('w') as output:
   resumed=await asyncio.to_thread(subprocess.run,[sys.executable,str(fixture/'resume.py')],cwd=Path.cwd(),env=env,stdout=output,stderr=subprocess.STDOUT,timeout=60 if sys.platform=='win32' else 20,check=False)
  assert resumed.returncode==0,(fixture/'beta-resume.log').read_text()
  after_ids={'alpha':after,'beta':json.loads((fixture/'beta-resumed.json').read_text())['note']}
  assert result.inventory.complete
  manifest=json.loads(result.manifest_bytes)
  assert manifest['consistency']=='coherent' and len(manifest['profile_ids'])==2
  source={item.logical_id:item for item in result.inventory.items}
  represented={row['logical_id'] for row in (*manifest['files'],*manifest['directories'])}
  groups={row['group_id']:set(row['members']) for row in manifest['dependency_groups']}
  for item in source.values():
   if item.shared_group and item.logical_id in represented:
    peers={peer.logical_id for peer in source.values() if peer.shared_group==item.shared_group and peer.logical_id in represented}
    group='group:'+hashlib.sha256(item.logical_id.encode()).hexdigest()
    assert peers<=groups[group],(item.logical_id,peers,groups[group])
  for row in manifest['directories']:
   item=source.get(row['logical_id'])
   if item and item.shared_group:
    meta=item.metadata
    assert row['root_id']==meta.root_id and row['parent_id']==meta.parent_id
    assert row['relative_path']==meta.relative_path
    assert row['metadata']=={'version':1,'mode':meta.mode,'mtime_ns':meta.mtime_ns}
  assert not any(row['owner_id']=='runtime.chatbook_scratch' for row in manifest['files'])
  scratch=[row for row in manifest['directories'] if row['logical_id'] in source and source[row['logical_id']].owner=='runtime.chatbook_scratch']
  assert len(scratch)==2 and all(row['relative_path']=='' and row['parent_id'] is None for row in scratch)
  for label in ('alpha','beta'):
   seed=json.loads((fixture/(label+'-seed.json')).read_text())
   profile=next(key.split(':')[1] for key,item in source.items() if item.owner=='config' and item.path==fixture/label/'config.toml')
   for owner in ('skills','chatbooks.registry','chatbooks.archives','notes.file_notes'):
    retained=[row for row in manifest['files'] if row['owner_id']==owner and row['logical_id'].startswith('profile:'+profile+':')]
    assert retained,(label,owner,'missing populated local content')
   notes=seed['notes_files']
   replica_row=next(row for row in manifest['files'] if row['owner_id']=='notes.file_notes' and source[row['logical_id']].path==Path(notes['path']))
   with closing(sqlite3.connect((result.root/replica_row['payload']).as_uri()+'?mode=ro',uri=True)) as database:
    assert database.execute('SELECT root,relative_path,hex(raw_bytes),content_hash,decoded_text,size,mtime_ns,deleted_at FROM files ORDER BY relative_path').fetchall()==[tuple(row) for row in notes['rows']['files']]
    assert database.execute('SELECT root,relative_path,hex(raw_bytes),content_hash,kind,session_key,created_at FROM revisions ORDER BY relative_path').fetchall()==[tuple(row) for row in notes['rows']['revisions']]
    assert database.execute('SELECT root,relative_path,is_prefix FROM protected_paths ORDER BY relative_path').fetchall()==[tuple(row) for row in notes['rows']['protected']]
   core_row=next(row for row in manifest['files'] if row['owner_id']=='db.chachanotes.primary' and row['logical_id'].startswith('profile:'+profile+':'))
   with closing(sqlite3.connect((result.root/core_row['payload']).as_uri()+'?mode=ro',uri=True)) as database:
    assert database.execute('SELECT id,version,file_path_on_disk,relative_file_path_on_disk,sync_root_folder,is_externally_synced,sync_strategy,file_extension FROM notes WHERE id=?',(seed['note'],)).fetchone()==tuple(notes['membership'])
   local=seed['local_content'];skill=local['skill']
   for relative,hex_data in skill['files'].items():
    original=Path(skill['root'])/relative
    rows=[row for row in manifest['files'] if row['owner_id']=='skills' and source[row['logical_id']].path==original]
    assert len(rows)==1,(label,relative)
    assert (result.root/rows[0]['payload']).read_bytes()==bytes.fromhex(hex_data)
   trusted=json.loads(bytes.fromhex(skill['files'][skill['manifest']]))['manifest']
   assert trusted['generation']==skill['generation'] and trusted['skills'][skill['name']]['snapshot_id']==skill['snapshot']
   book=local['book']
   archive_row=next(row for row in manifest['files'] if row['owner_id']=='chatbooks.archives' and source[row['logical_id']].path==Path(book['path']))
   archive_bytes=(result.root/archive_row['payload']).read_bytes()
   assert hashlib.sha256(archive_bytes).hexdigest()==book['digest']
   registry_rows=[row for row in manifest['files'] if row['owner_id']=='chatbooks.registry']
   assert len(registry_rows)==2
   assert all(source[row['logical_id']].path==registry for row in registry_rows)
   assert len({source[row['logical_id']].shared_group for row in registry_rows})==1 and source[registry_rows[0]['logical_id']].shared_group
   assert len({(result.root/row['payload']).read_bytes() for row in registry_rows})==1
   for registry_row in registry_rows:
    document=json.loads((result.root/registry_row['payload']).read_text())
    assert len(document['records'])==2
    record=next(row for row in document['records'] if row['id']==book['record']['id'])
    for field in ('id','name','metadata','created_at','updated_at'):assert record[field]==book['record'][field]
    assert record['file_path'] is None and record['__chatbook_archive_reference']=={'logical_id':archive_row['logical_id']}
    assert archive_row['logical_id'] in source[registry_row['logical_id']].dependencies
   assert registry.read_bytes()==registry_before
   for owner,expected in seed['durable_files'].items():
    row=next(row for row in manifest['files'] if row['owner_id']==owner and source[row['logical_id']].path==Path(expected['path']))
    assert source[row['logical_id']].status=='included'
    assert (result.root/row['payload']).read_bytes()==bytes.fromhex(expected['hex'])
   for owner,leaf in (('chat.dictionaries',label+'-dictionary.md'),('generation.styles',label+'-retained.toml'),('config.history','config.toml.bak'),('notes.templates','note_templates.json')):
    retained_files=[row for row in manifest['files'] if row['owner_id']==owner and source[row['logical_id']].path.name==leaf and source[row['logical_id']].path.is_relative_to(fixture/label)]
    assert len(retained_files)==1,(label,owner,'missing retained file')
   import tomllib
   history=seed['config_history']
   history_rows=[row for row in manifest['files'] if row['owner_id']=='config.history' and source[row['logical_id']].path==Path(history['path'])]
   assert len(history_rows)==1
   history_bytes=(result.root/history_rows[0]['payload']).read_bytes()
   historical=tomllib.loads(history_bytes.decode())
   assert history['secret'].encode() not in history_bytes
   assert 'api_key' not in historical.get('api_settings',{}).get('openai',{})
   assert historical['roundtrip_history']==history['ordinary']
   assert historical['database']==history['database']
   assert Path(history['path']).read_bytes()==bytes.fromhex(history['hex'])
   (fixture/(label+'-history-captured.json')).write_text(json.dumps({'logical_id':history_rows[0]['logical_id'],'hex':history_bytes.hex()}))
   collections=next(row for row in manifest['files'] if row['owner_id']=='db.library_collections' and source[row['logical_id']].path.is_relative_to(fixture/label))
   with closing(sqlite3.connect((result.root/collections['payload']).as_uri()+'?mode=ro',uri=True)) as db:
    assert db.execute('SELECT name FROM library_collections WHERE name=?',(label+' collection',)).fetchall()==[(label+' collection',)]
   for owner,expected in seed['registries'].items():
    row=next(row for row in manifest['files'] if row['owner_id']==owner and source[row['logical_id']].path==Path(expected['path']))
    assert source[row['logical_id']].status=='included'
    with closing(sqlite3.connect((result.root/row['payload']).as_uri()+'?mode=ro',uri=True)) as db:
     if owner=='db.library_collections':
      assert db.execute('SELECT name,description FROM library_collections WHERE collection_id=?',(expected['id'],)).fetchone()==(label+' collection',label+' retained collection')
      assert db.execute('SELECT collection_id,source_type,source_id,title FROM library_collection_items WHERE membership_id=?',(expected['member'],)).fetchone()==(expected['id'],'note',seed['note'],label+' linked note')
     elif owner=='db.workspaces':
      assert db.execute('SELECT name,description,authority,sync_status,active FROM workspace_records WHERE workspace_id=?',(expected['id'],)).fetchone()==(label+' workspace',label+' retained workspace','local-only','not-configured',0)
      assert db.execute('SELECT workspace_id,item_type,item_id,title FROM workspace_memberships WHERE membership_id=?',(expected['member'],)).fetchone()==(expected['id'],'note',seed['note'],label+' linked note')
     elif owner=='db.subscriptions':
      assert db.execute('SELECT name,source,description,is_active,auto_ingest FROM subscriptions WHERE id=?',(expected['id'],)).fetchone()==(label+' dormant feed','https://example.invalid/'+label+'.xml',label+' retained source',0,0)
     elif owner=='db.scheduled_tasks':
      assert db.execute('SELECT owner_id,title,body,schedule_kind,run_at,enabled FROM reminder_tasks WHERE id=?',(expected['id'],)).fetchone()==('local',label+' disabled reminder',label+' retained body','one_time',expected['run_at'],0)
     elif owner=='db.evals':
      evaluation=db.execute('SELECT name,task_type,description,config_data,dataset_id FROM eval_tasks WHERE id=?',(expected['id'],)).fetchone()
      assert evaluation[:3]==(label+' retained evaluation','question_answer',label+' saved definition') and evaluation[4] is None
      assert json.loads(evaluation[3])=={'metrics':['accuracy'],'__tldw_eval_metadata__':{'fixture':label}}
     elif owner=='kanban.local':
      assert db.execute('SELECT name,description FROM kanban_boards WHERE id=?',(expected['board'],)).fetchone()==(label+' board',label+' retained board')
      assert db.execute('SELECT board_id,name FROM kanban_lists WHERE id=?',(expected['column'],)).fetchone()==(expected['board'],'Backlog')
      assert db.execute('SELECT board_id,list_id,title,description,due_date FROM kanban_cards WHERE id=?',(expected['card'],)).fetchone()==(expected['board'],expected['column'],label+' retained card',label+' card bytes',None)
     elif owner=='runtime.event_state':
      event=db.execute('SELECT event_id,source_authority,entity_ref,payload_hash,payload,transport_type FROM event_records WHERE event_key=?',(expected['key'],)).fetchone()
      assert event[:2]==(expected['event_id'],'local') and event[3]==expected['hash'] and event[5]=='local_producer'
      assert json.loads(event[2])=={'type':'notification','id':seed['domains']['notification']['id']}
      assert json.loads(event[4])=={'title':label+' retained event'}
     elif owner=='runtime.sync_state':
      assert db.execute('SELECT source_authority,profile_mode,last_error,last_mirror_report_id,updated_at FROM sync_profile_state WHERE workspace_scope=?',(expected['key']['workspace_scope'],)).fetchone()==('local','local_only',label+' retained offline status',None,expected['updated_at'])
     else:raise AssertionError(owner)
   for owner,leaf in (('db.chachanotes.primary','notes.db'),('db.media.primary','media.db'),('research.local','research.db')):
    row=next(row for row in manifest['files'] if row['owner_id']==owner and source[row['logical_id']].path==fixture/label/'custom'/leaf)
    with closing(sqlite3.connect(result.root/row['payload'])) as db:
     if owner=='db.chachanotes.primary':
      assert db.execute('SELECT content,deleted FROM notes WHERE id=?',(seed['note'],)).fetchone()==(label+' native note bytes',0)
      assert db.execute('SELECT content,deleted FROM notes WHERE id=?',(seed['deleted'],)).fetchone()==('Retained soft deletion '+label,1)
      assert db.execute('SELECT content FROM messages WHERE id=? AND conversation_id=?',(seed['message'],seed['conversation'])).fetchone()==(label+' message bytes',)
      assert db.execute('SELECT 1 FROM notes WHERE id=?',(after_ids[label],)).fetchone() is None
      study=seed['domains']['study'];quiz=seed['domains']['quiz']
      assert db.execute('SELECT name,description,card_count,is_deleted FROM decks WHERE id=?',(study['deck'],)).fetchone()==(label+' study','Retained local deck',1,0)
      card=db.execute('SELECT deck_id,front,back,tags,type,metadata,is_deleted FROM flashcards WHERE id=?',(study['card'],)).fetchone()
      assert card[:5]==(study['deck'],label+' question',label+' answer','retained '+label,'basic')
      assert json.loads(card[5])=={'notes':label+' study note'} and card[6]==0
      assert db.execute('SELECT name,description,total_questions,deleted FROM quizzes WHERE id=?',(quiz['quiz'],)).fetchone()==(label+' quiz','Stored completed quiz',1,0)
      question=db.execute('SELECT quiz_id,question_type,question_text,correct_answer,points,deleted FROM quiz_questions WHERE id=?',(quiz['question'],)).fetchone()
      assert question[:3]==(quiz['quiz'],'fill_blank',label+' retained answer?')
      assert question[3]==label and question[4:]==(2,0)
      attempt=db.execute('SELECT quiz_id,completed_at,score,total_possible,questions_snapshot,answers FROM quiz_attempts WHERE id=?',(quiz['attempt'],)).fetchone()
      assert attempt[:4]==(quiz['quiz'],quiz['completed_at'],2,2)
      questions=json.loads(attempt[4]);answers=json.loads(attempt[5])
      assert len(questions)==len(answers)==1 and questions[0]['id']==quiz['question']
      assert questions[0]['question_text']==label+' retained answer?' and questions[0]['correct_answer']==label
      assert answers[0]['question_id']==quiz['question'] and answers[0]['user_answer']==label
      assert answers[0]['is_correct'] is True and answers[0]['points_awarded']==2
      for alias_owner in ('study.local','quiz.local'):
       alias=next(peer for peer in manifest['files'] if peer['owner_id']==alias_owner and source[peer['logical_id']].path==source[row['logical_id']].path)
       assert row['logical_id'] in source[alias['logical_id']].dependencies
       assert alias['sha256']==row['sha256']
     elif owner=='db.media.primary':
      assert db.execute('SELECT content FROM Media WHERE id=?',(seed['media'],)).fetchone()==(label+' media bytes',)
     else:
      assert db.execute('SELECT query FROM research_sessions WHERE id=?',(seed['research'],)).fetchone()==(label+' research query',)
      assert db.execute('SELECT deleted FROM research_sessions WHERE id=?',(seed['deleted_research'],)).fetchone()==(1,)
   assert any(row['logical_id'] in source and source[row['logical_id']].owner=='chatbooks.archives' and source[row['logical_id']].path==Path(seed['empty']) for row in manifest['directories'])
   for owner,domain in (('writing.local','writing'),('notifications.client','notification')):
    expected=seed['domains'][domain]
    row=next(row for row in manifest['files'] if row['owner_id']==owner and source[row['logical_id']].path==Path(expected['path']))
    with closing(sqlite3.connect((result.root/row['payload']).as_uri()+'?mode=ro',uri=True)) as db:
     if domain=='writing':
      assert db.execute('SELECT title FROM writing_projects WHERE id=?',(expected['project'],)).fetchone()==(label+' writing',)
      assert db.execute('SELECT project_id,title FROM writing_chapters WHERE id=?',(expected['chapter'],)).fetchone()==(expected['project'],label+' chapter')
      assert db.execute('SELECT chapter_id,project_id,content_markdown FROM writing_scenes WHERE id=?',(expected['scene'],)).fetchone()==(expected['chapter'],expected['project'],label+' revised scene')
      version=db.execute('SELECT entity_type,entity_id,version_number,label,payload_json FROM writing_versions WHERE id=?',(expected['version'],)).fetchone()
      assert version[:4]==('scene',expected['scene'],expected['version_number'],'before edit')
      history=json.loads(version[4])
      assert history['content_markdown']==label+' original scene'
      assert history['chapter_id']==expected['chapter'] and history['project_id']==expected['project']
     else:
      notification=db.execute('SELECT category,title,message,source_backend,source_entity_kind,source_entity_id,payload,is_read,is_dismissed,read_at,dismissed_at FROM client_notifications WHERE id=?',(expected['id'],)).fetchone()
      assert notification[:6]==('study',label+' completed quiz',label+' durable completion','local','study_quiz_attempt',seed['domains']['quiz']['attempt'])
      assert json.loads(notification[6])=={'quiz_id':seed['domains']['quiz']['quiz'],'attempt_id':seed['domains']['quiz']['attempt']}
      assert notification[7:]==(1,1,expected['read_at'],expected['dismissed_at'])
  prompt_rows=[row for row in manifest['files'] if row['owner_id']=='db.prompts.primary']
  assert len(prompt_rows)==2 and len({row['sha256'] for row in prompt_rows})==1
  with closing(sqlite3.connect(result.root/prompt_rows[0]['payload'])) as db:
   assert db.execute("SELECT name,user_prompt FROM Prompts WHERE name IN ('alpha prompt','beta prompt') ORDER BY name").fetchall()==[('alpha prompt','alpha prompt bytes'),('beta prompt','beta prompt bytes')]
  jobs=[row for row in manifest['files'] if row['owner_id']=='db.library_ingest_jobs']
  assert len(jobs)==2
  for row in jobs:
   with closing(sqlite3.connect(result.root/row['payload'])) as db:
    assert db.execute('SELECT state FROM ingest_jobs').fetchall()==[('queued',)]
  sealed=await asyncio.to_thread(write_archive,result,destination,password=None,cancel=cancel)
  acquired=await asyncio.to_thread(archive_reader.acquire,sealed.path,fixture/'readback',ArchiveLimits(),None,cancel)
  assert acquired.manifest_bytes==sealed.manifest_bytes
  with zipfile.ZipFile(acquired.path) as archive:
   assert archive.read('manifest.json')==result.manifest_bytes
   for row in manifest['files']:
    assert hashlib.sha256(archive.read(row['payload'])).hexdigest()==row['sha256']
  assert not blocked_attempts(),blocked_attempts()
  print('TWO_PROFILE_COMPLETE_CAPTURE_AND_RESUME',flush=True)
 finally:
  watchdog.cancel();cancel.set();monitoring.cancel();await asyncio.gather(monitoring,return_exceptions=True)
  await app._shutdown_app_owned_lifecycles()
  await app.tts_service.close();await app.tts_service.wait_closed()
asyncio.run(main())
""",
    )
)


def _run_profile_child(root, name, script, environment, *, timeout=60):
    """Run one fixed private fixture program and preserve its full native output."""
    environment = {**environment, "PYTHONIOENCODING": "utf-8"}
    # Windows' native per-file barriers made the finite seed exceed 60 seconds
    # while still creating records. Retain a stack at the previous observer bound.
    if sys.platform == "win32" and name.startswith("seed-"):
        script = (
            "from pathlib import Path\n"
            "from Tests.Backup_Recovery.thread_diagnostics import observe_threads\n"
            + "stop_diagnostics=observe_threads(Path("
            + repr(str(root / (name + "-stacks.log")))
            + "),interval=55)\n"
            + script
            + "\nstop_diagnostics()\n"
        )
        timeout = 180
    elif sys.platform == "win32":
        # Two profiles require a full capture and two sequential native opens.
        # The capture's cancellation watchdog remains inside its child limit.
        timeout = 600 if name == "stage2-restore" else 360
    program = root / (name + ".py")
    program.write_text(script, encoding="utf-8")
    output_path = root / (name + ".log")
    from Tests.Backup_Recovery.restart_observation import _wait_while_busy

    with output_path.open("w", encoding="utf-8") as output:
        # Fixed interpreter and fixture-owned source; no shell or external command.
        process = subprocess.Popen(  # nosec B603
            [sys.executable, str(program)],
            cwd=root
            if environment.get("TLDW_TEST_INSTALLED_PACKAGE")
            else Path(__file__).resolve().parents[2],
            env=environment,
            stdout=output,
            stderr=subprocess.STDOUT,
        )
        # TASK-41116: the fixed budget (60 s) killed capture children that were
        # only slow at load ~105; fail once the child stops using CPU (a hang),
        # with the old budget, ten times over, as a cap.
        returncode = _wait_while_busy(process, idle=60, timeout=10 * timeout)
    assert returncode == 0, output_path.read_text(encoding="utf-8")[-14000:]
    return output_path.read_text(encoding="utf-8")


_CHILD_ENVIRONMENT_KEYS = (
    "PATH",
    "LANG",
    "LC_ALL",
    "GOMODCACHE",
    "GOCACHE",
    "GOPROXY",
    "SYSTEMROOT",
    "WINDIR",
    "SYSTEMDRIVE",
    "COMSPEC",
    "PATHEXT",
    "TEMP",
    "TMP",
)


def _base_child_environment():
    """Retain only toolchain and native Windows interpreter requirements."""
    return {
        **{
            key: os.environ[key] for key in _CHILD_ENVIRONMENT_KEYS if key in os.environ
        },
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
    }


def test_roundtrip_child_environment_preserves_windows_runtime_without_secrets(
    monkeypatch,
):
    """Nested Windows Python needs system variables but never inherited secrets."""
    required = (
        "SYSTEMROOT",
        "WINDIR",
        "SYSTEMDRIVE",
        "COMSPEC",
        "PATHEXT",
        "TEMP",
        "TMP",
    )
    for key in required:
        monkeypatch.setenv(key, "fixture-" + key.lower())
    monkeypatch.setenv("UNRELATED_SECRET", "must-not-cross-child-boundary")

    environment = _base_child_environment()

    assert {key: environment[key] for key in required} == {
        key: "fixture-" + key.lower() for key in required
    }
    assert "UNRELATED_SECRET" not in environment
    assert environment["PYTHONUTF8"] == "1"
    assert environment["PYTHONIOENCODING"] == "utf-8"


def test_restore_child_environment_pins_the_null_keyring_backend(tmp_path):
    """TASK-42479: the restore child moves HOME; never the OS keyring."""
    environment = _isolated_environment(tmp_path, {})

    assert environment.get("PYTHON_KEYRING_BACKEND") == "keyring.backends.null.Keyring"


def _capture_two_profiles(tmp_path, installed_package=None):
    """Stage1: A is live, B is closed at capture; this is not restore qualification."""
    root = tmp_path.resolve()
    for name in ("home", "xdg-config", "xdg-data", "cache", "tmp", "shared"):
        (root / name).mkdir(mode=0o700)
    environment = _base_child_environment()
    environment.update(
        HOME=str(root / "home"),
        PYTHON_KEYRING_BACKEND="keyring.backends.null.Keyring",
        USERPROFILE=str(root / "home"),
        XDG_CONFIG_HOME=str(root / "xdg-config"),
        XDG_DATA_HOME=str(root / "xdg-data"),
        XDG_CACHE_HOME=str(root / "cache"),
        TMPDIR=str(root / "tmp"),
        ROUNDTRIP_FIXTURE=str(root),
        ROUNDTRIP_TEST_ROOT=str(Path(__file__).resolve().parents[2]),
        TLDW_TEST_MODE="1",
        TLDW_DISABLE_CONFIG_WATCH="1",
        PYTHONPATH=str(Path(__file__).resolve().parents[2]),
    )
    if installed_package is not None:
        environment["TLDW_TEST_INSTALLED_PACKAGE"] = str(installed_package)
        environment["PYTHONPATH"] = os.pathsep.join(
            (str(installed_package), environment["ROUNDTRIP_TEST_ROOT"])
        )
    for name in ("alpha", "beta"):
        profile = root / name
        # Not mkdir(parents=True): that leaves the profile at the umask mode,
        # and the config companion guard refuses a group/other-readable
        # selector parent (config_companion_parent_unsafe, TASK-41116).
        profile.mkdir(mode=0o700)
        (profile / "custom").mkdir(mode=0o700)
        (profile / "data").mkdir(mode=0o700)
        selector = profile / "config.toml"
        selector.write_text(
            '[general]\nusers_name="default_user"\ndefault_tab="settings"\n'
            "[first_run]\nsetup_completed=true\n[splash_screen]\nenabled=false\n"
            "[AppRAGSearchConfig.rag.indexing]\nenabled=false\n"
            f"[paths]\ndata_dir={json.dumps(str(profile / 'data'))}\n"
            "[database]\n"
            + "".join(
                f"{key}={json.dumps(str(path))}\n"
                for key, path in (
                    ("chachanotes_db_path", profile / "custom" / "notes.db"),
                    ("media_db_path", profile / "custom" / "media.db"),
                    ("research_db_path", profile / "custom" / "research.db"),
                    ("prompts_db_path", root / "shared" / "prompts.db"),
                )
            ),
            encoding="utf-8",
        )
        selector.chmod(0o600)
        (root / (name + "-input.txt")).write_text("Queued input " + name)
        selected = dict(environment, TLDW_CONFIG_PATH=str(selector))
        assert "SEEDED " + name in _run_profile_child(
            root, "seed-" + name, _SEED, selected
        )
    environment["TLDW_CONFIG_PATH"] = str(root / "alpha" / "config.toml")
    assert "BOUND_BOTH" in _run_profile_child(root, "bind", _BIND, environment)
    (root / "resume.py").write_text(_RESUME, encoding="utf-8")
    assert "TWO_PROFILE_COMPLETE_CAPTURE_AND_RESUME" in _run_profile_child(
        root, "capture", _CAPTURE, environment
    )
    return root, environment


# TASK-41116 review r15bt-rev1: at -n 4 and load 67-110 these two capture
# nodes ran 332-403 s to completion, past the job's 300 s per-test limit; the
# limit is about 2x the slowest case recorded in the owner job's files (417 s,
# test_restore_data_groups).
@pytest.mark.timeout(840)
def test_two_known_profiles_complete_capture_preserves_native_state_and_resumes(
    tmp_path,
):
    _capture_two_profiles(tmp_path)


_PLAN_ISOLATED = (
    _PRIVATE
    + r"""
from tldw_chatbook.Backup_Recovery.archive_reader import acquire,verify_sealed
from tldw_chatbook.Backup_Recovery.limits import ArchiveLimits
from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore
assert 'tldw_chatbook.config' not in sys.modules
archive=acquire(fixture/'two-profiles.tldw-backup.zip',fixture/'stage2-acquired',ArchiveLimits(),None,threading.Event())
doc=verify_sealed(archive)
assert doc.consistency=='coherent' and len(doc.profile_ids)==2
destination=fixture/'restore-destinations'
roots={row.logical_id:row for row in doc.directories if row.parent_id is None}
producer={row.logical_id:row for row in doc.producer_inventory}
profiles={profile:('first','second')[index] for index,profile in enumerate(doc.profile_ids)}
names={profile:'recovered-'+label for profile,label in profiles.items()}
mapping={}
# Exact installed destinations for this finite captured cohort; new owners must
# be reviewed explicitly instead of silently landing in a miscellaneous folder.
custom={'db.chachanotes.primary','chat.attachments','notes.sync_bindings','quiz.local','study.local','db.media.primary','research.local'}
ordinary={'db.evals','db.library_collections','db.library_ingest_jobs','db.scheduled_tasks','db.subscriptions','db.workspaces','kanban.local','mcp.targets','notifications.client','runtime.event_state','runtime.sync_state','writing.local','chat.prompt_history','personas','chat.dictionary_history','chat.grammars','feedback','audio.history','notes.file_notes'}
trees={'chat.dictionaries':'chat_dicts','chatbooks.archives':'chatbooks','skills':'skills','runtime.chatbook_scratch':'temp','rag.definitions':'rag_profiles','chunking.templates':'chunking_templates','generation.styles':'image_generation_styles'}
for key,row in roots.items():
 owner=producer[key].owner_id
 if row.synthetic:
  members=[item for item in doc.files if item.root_id==key]
  assert len(members)==1,(key,members)
  member=members[0]
  assert member.owner_id==owner and member.logical_id.startswith('profile:')
  profile=member.logical_id.split(':')[1]
 else:
  assert key.startswith('profile:'),key
  profile=key.split(':')[1]
 home=destination/profiles[profile]
 data=home/'data'/names[profile]
 if row.synthetic:
  if owner in {'config','config.history','notes.templates','runtime.source_state','ui.state','ui.emoji_recents'}:target=home/'config'
  elif owner in custom:target=home/'custom'
  elif owner in {'db.prompts.primary','chatbooks.registry'}:target=destination/'shared-prompts'
  elif owner=='eval.definitions':target=destination/'inactive-eval'
  else:
   assert owner in ordinary,(key,owner)
   target=data
 else:
  if owner=='persona.visual_identity_builtin':target=destination/'inactive-builtin'
  elif owner=='ui.themes':target=home/'config'/'themes'
  else:
   assert owner in trees,(key,owner)
   target=data/trees[owner]
 mapping[key]=target
for profile,label in profiles.items():mapping[f'profile:{profile}:paths.data_dir']=destination/label/'data'
builtin=[key for key in roots if producer[key].owner_id=='persona.visual_identity_builtin']
assert len(builtin)==2 and all(not roots[key].synthetic for key in builtin)
assert producer[builtin[0]].shared_group and producer[builtin[0]].shared_group==producer[builtin[1]].shared_group
assert mapping[builtin[0]]==mapping[builtin[1]] and not mapping[builtin[0]].exists()
assert set(roots)<=mapping.keys()
(fixture/'stage2-manifest.json').write_bytes(archive.manifest_bytes)
evidence={'archive':str(archive.path),'archive_digest':archive.digest,'destinations':{key:str(value) for key,value in mapping.items()},'profile_names':names,'shared_builtin_roots':builtin,'shared_builtin_group':producer[builtin[0]].shared_group}
(fixture/'stage2-mapping.json').write_text(json.dumps(evidence,sort_keys=True,indent=2))
try:
 plan=plan_restore(archive,mode='isolated',destinations=mapping,target=None,profile_names=names)
except ValueError as error:
 (fixture/'stage2-refusal.json').write_text(json.dumps({'type':type(error).__name__,'reason':str(error)}))
 raise
assert dict(plan.destinations)=={key:mapping[key] for key in roots}
assert {row.logical_id for row in doc.files}<=set(dict(plan.restore))
assert {row.logical_id for row in doc.directories if not row.synthetic}<=set(dict(plan.restore))
assert {dict(plan.restore)[key] for key in builtin}=={destination/'inactive-builtin'}
assert not any(path.exists() for path in mapping.values())
assert not blocked_attempts(),blocked_attempts()
print('TWO_PROFILE_ISOLATED_PLAN_VALIDATED',flush=True)
"""
)


def _isolated_environment(root, environment):
    """Give restoration its own private selectors and native control storage."""
    for name in (
        "restore-home",
        "restore-config",
        "restore-data",
        "restore-cache",
        "restore-tmp",
        "restore-destinations",
    ):
        (root / name).mkdir(mode=0o700)
    selector = root / "restore-config" / "config.toml"
    selector.write_text('[general]\nusers_name="restore-parent"\n', encoding="utf-8")
    selector.chmod(0o600)
    return dict(
        environment,
        HOME=str(root / "restore-home"),
        PYTHON_KEYRING_BACKEND="keyring.backends.null.Keyring",
        USERPROFILE=str(root / "restore-home"),
        XDG_CONFIG_HOME=str(root / "restore-config"),
        XDG_DATA_HOME=str(root / "restore-data"),
        XDG_CACHE_HOME=str(root / "restore-cache"),
        TMPDIR=str(root / "restore-tmp"),
        TLDW_CONFIG_PATH=str(selector),
    )


# TASK-41116 review r15bt-rev1: at -n 4 and load 67-110 these two capture
# nodes ran 332-403 s to completion, past the job's 300 s per-test limit; the
# limit is about 2x the slowest case recorded in the owner job's files (417 s,
# test_restore_data_groups).
@pytest.mark.timeout(840)
def test_two_captured_profiles_plan_shared_concrete_roots_for_isolated_restore(
    tmp_path,
):
    """Stage2a plans every earned root; it does not publish or approve owners."""
    root, environment = _capture_two_profiles(tmp_path)
    environment = _isolated_environment(root, environment)
    assert "TWO_PROFILE_ISOLATED_PLAN_VALIDATED" in _run_profile_child(
        root, "stage2-plan", _PLAN_ISOLATED, environment
    )


_OPEN_RESTORED = r"""
import asyncio,json,sys
from datetime import datetime
from pathlib import Path
from Tests.network_guard import install,blocked_attempts
install()
for name in ('sounddevice','pyaudio'):sys.modules[name]=None
fixture=Path(sys.argv[-1]);args=sys.argv[1:-1]
profile=args[args.index('--recovery-profile')+1]
control=Path(args[args.index('--recovery-control-root')+1])
attempt=args[args.index('--recovery-launch-attempt')+1]
expected=json.loads((fixture/'stage2-installed.json').read_text())[profile]
seed=json.loads((fixture/(expected['label']+'-seed.json')).read_text())
sys.argv=['tldw-chatbook',*args,'--help']
from tldw_chatbook.cli import main_cli_runner
try:main_cli_runner()
except SystemExit as error:assert error.code in (None,0),error
from tldw_chatbook.app import TldwCli
from tldw_chatbook.Backup_Recovery.profile_open import opened_receipt
import tldw_chatbook
assert str(Path(tldw_chatbook.__file__).resolve())==expected['package']
from tldw_chatbook.Library.library_ingest_jobs import IngestJobState
assert opened_receipt(profile,control,attempt) is None
async def main():
 app=TldwCli()
 async with app.run_test(size=(100,36)):
  async with asyncio.timeout(20):
   while not getattr(app,'_recovery_open_checked',False):await asyncio.sleep(.03)
  receipt=opened_receipt(profile,control,attempt)
  assert receipt is not None
  assert app._initial_screen_pushed and app._ui_ready
  assert receipt.installation_id==app.client_id==expected['installation_id']
  assert str(app.chachanotes_db.db_path)==expected['core']
  assert str(app.media_db.db_path)==expected['media']
  assert str(app.prompts_db.db_path)==expected['prompts']
  label=expected['label'];core=app.chachanotes_db
  import hashlib,zipfile
  from tldw_chatbook.Notes.file_notes_replica import FileNotesReplica
  from tldw_chatbook.Utils.paths import get_user_data_dir as file_notes_data_dir
  from contextlib import closing
  import sqlite3
  notes=seed['notes_files'];root_key=notes['root']
  replica=FileNotesReplica(file_notes_data_dir()/'file_notes.sqlite')
  assert str(replica.db_path)==expected['replica'] and str(replica.db_path)!=notes['path']
  try:
   assert replica.get_bytes(root_key,'linked.md')==bytes.fromhex(notes['current'])
   assert replica.get_restore_bytes(root_key,'linked.md') is None
   assert replica.get_bytes(root_key,'deleted.md')==replica.get_restore_bytes(root_key,'deleted.md')==bytes.fromhex(notes['deleted'])
   assert replica.list_deleted(root_key)==['deleted.md']
   assert [list(row) for row in replica.list_active_files(root_key)]==notes['active_rows']
   assert replica.is_protected(root_key,'linked.md') and not replica.is_protected(root_key,'deleted.md')
   assert replica.search(root_key,'replicacurrent')==['linked.md']
  finally:replica.close()
  with closing(sqlite3.connect(Path(expected['replica']).as_uri()+'?mode=ro',uri=True)) as database:
   assert database.execute('SELECT root,relative_path,hex(raw_bytes),content_hash,decoded_text,size,mtime_ns,deleted_at FROM files ORDER BY relative_path').fetchall()==[tuple(row) for row in notes['rows']['files']]
   assert database.execute('SELECT root,relative_path,hex(raw_bytes),content_hash,kind,session_key,created_at FROM revisions ORDER BY relative_path').fetchall()==[tuple(row) for row in notes['rows']['revisions']]
   assert database.execute('SELECT root,relative_path,is_prefix FROM protected_paths ORDER BY relative_path').fetchall()==[tuple(row) for row in notes['rows']['protected']]
  linked=app.chachanotes_db.get_note_by_id(seed['note'])
  fields=('id','version','file_path_on_disk','relative_file_path_on_disk','sync_root_folder','is_externally_synced','sync_strategy','file_extension')
  assert [linked[field] for field in fields]==notes['membership']
  assert (Path(root_key)/'linked.md').read_bytes()==bytes.fromhex(notes['current'])
  assert not (Path(root_key)/'deleted.md').exists()
  skills=app.local_skills_service;trust=app.local_skill_trust_service
  local=seed['local_content'];skill=local['skill']
  assert str(skills.store_dir)==expected['skills'] and str(skills.store_dir)!=skill['root']
  listed=await skills.list_skills()
  retained=next(row for row in listed['skills'] if row['name']==skill['name'])
  assert retained['description']==label+' captured skill' and retained['trust_blocked']
  assert trust.recovery_posture()=='recovery_review'
  assert not trust.script_execution_granted(skill['name'])
  assert all((skills.store_dir/relative).read_bytes()==bytes.fromhex(hex_data) for relative,hex_data in skill['files'].items())
  assert not list((skills.store_dir/'trust').glob('recovery-*'))
  books=app.local_chatbook_service
  assert books.registry_path==Path(expected['prompts']).with_name('tldw_chatbook_chatbooks.json')
  registry_before=books.registry_path.read_bytes()
  assert len(await books.list_chatbooks())==2
  installed=json.loads((fixture/'stage2-installed.json').read_text())
  for other in installed.values():
   other_seed=json.loads((fixture/(other['label']+'-seed.json')).read_text());book=other_seed['local_content']['book']
   record=await books.get_chatbook(book['record']['id'])
   archive=Path(other['archives'])/Path(book['path']).name
   assert record['file_path']==str(archive) and '__chatbook_archive_reference' not in record
   for field in ('id','name','metadata','created_at','updated_at'):assert record[field]==book['record'][field]
   assert hashlib.sha256(archive.read_bytes()).hexdigest()==book['digest']
   preview=await books.preview_chatbook(archive)
   assert preview['success'] and preview['manifest']==book['manifest'],preview
   note_item=next(row for row in preview['manifest']['content_items'] if row['id']==str(other_seed['note']))
   with zipfile.ZipFile(archive) as zipped:assert other['label']+' native note bytes' in zipped.read(note_item['file_path']).decode()
  assert books.registry_path.read_bytes()==registry_before
  import tomllib
  from tldw_chatbook.config import read_cli_config_backup_serialized,get_cli_config_path
  from tldw_chatbook.Notes.template_store import read_templates
  captured_history=json.loads((fixture/(label+'-history-captured.json')).read_text())
  recovered_history=read_cli_config_backup_serialized()
  assert recovered_history.encode()==bytes.fromhex(captured_history['hex'])
  history=tomllib.loads(recovered_history)
  assert seed['config_history']['secret'] not in recovered_history
  assert 'api_key' not in history.get('api_settings',{}).get('openai',{})
  assert history['roundtrip_history']==seed['config_history']['ordinary']
  assert history['database']==seed['config_history']['database']
  assert get_cli_config_path().with_suffix('.toml.bak')!=Path(seed['config_history']['path'])
  assert read_templates()=={label+'_retained':seed['note_template']}
  assert (get_cli_config_path().parent/'note_templates.json').read_bytes()==bytes.fromhex(seed['durable_files']['notes.templates']['hex'])
  from tldw_chatbook.Chat.prompt_history import PromptHistory,default_prompt_history_path
  from tldw_chatbook.Widgets.emoji_picker import load_recent_emojis
  history=PromptHistory(default_prompt_history_path());await history.load()
  assert history.size==1 and history.complete(label)==label+' retained input'
  assert load_recent_emojis()==['★' if label=='alpha' else '✓']
  durable=seed['durable_api']
  persona=app.local_character_persona_service.get_persona_profile(durable['persona'])
  assert persona['system_prompt']==label+' retained persona prompt' and not persona['is_active']
  version=app.local_chat_dictionary_service.get_version(durable['dictionary'],durable['dictionary_revision'])
  assert version['snapshot']['description']==label+' retained dictionary history'
  from tldw_chatbook.Character_Chat import Chat_Dictionary_Lib as dictionaries
  exported=next(row for row in dictionaries.list_available_dictionary_files() if row['name']==label+'-dictionary')
  exported_path=Path(exported['path'])
  assert dictionaries.parse_user_dict_markdown_file(str(exported_path),str(exported_path.parent))=={label+'-term':label+' retained definition'}
  from tldw_chatbook.Media_Creation.generation_templates import get_all_templates
  from tldw_chatbook.config import get_user_data_dir
  style=get_all_templates(reload=True)[label+'-retained']
  assert style.name==label+' retained style' and style.category=='Custom'
  assert style.description==label+' style description' and style.base_prompt=='{{subject}}, '+label+' retained light'
  assert style.negative_prompt==label+' unwanted detail'
  assert exported_path==get_user_data_dir()/'chat_dicts'/(label+'-dictionary.md')
  for owner,path in (('chat.dictionaries',exported_path),('generation.styles',get_user_data_dir()/'image_generation_styles'/(label+'-retained.toml'))):
   assert path.is_absolute() and path!=Path(seed['durable_files'][owner]['path'])
   assert path.read_bytes()==bytes.fromhex(seed['durable_files'][owner]['hex'])
  grammar=await app.local_chat_grammars_service.get_grammar(durable['grammar'])
  assert grammar['grammar_text']=='root ::= "'+label+'"' and grammar['validation_status']=='unchecked'
  feedback=await app.local_feedback_service.get_feedback(durable['feedback'])
  assert feedback['conversation_id']==seed['conversation'] and feedback['message_id']==seed['message']
  assert feedback['helpful'] is True and feedback['user_notes']==label+' retained feedback'
  audio=await app.local_audio_services_service.get_tts_history_entry(durable['audio'])
  assert audio['text']==label+' spoken input' and audio['content']==(label+' retained audio bytes').encode() and audio['favorite']
  template=app.local_rag_admin_service.get_template(durable['template'])
  assert template['description']==label+' chunking template'
  template_body=json.loads(template['template_json'])
  assert template_body['chunking']=={'method':'words','config':{'max_size':100}}
  registries=seed['registries']
  from tldw_chatbook.Library.library_tool_contract import make_public_id
  collections=app.local_library_collections_service
  retained=registries['db.library_collections'];collection=collections.get_collection(retained['id'])
  assert collection.name==label+' collection' and collection.description==label+' retained collection' and collection.item_count==1
  members=collections.get_library_collection(retained['id'])['members']
  assert len(members)==1 and members[0]['membership_id']==retained['member']
  assert members[0]['item_id']==make_public_id('note',str(seed['note'])) and members[0]['title']==label+' linked note'
  workspaces=app.workspace_registry_service
  retained=registries['db.workspaces'];workspace=workspaces.get_workspace(retained['id'])
  assert workspace.name==label+' workspace' and workspace.description==label+' retained workspace'
  assert workspace.authority=='local-only' and workspace.sync_status=='not-configured' and not workspace.active
  members=workspaces.list_workspace_memberships(retained['id'])
  assert len(members)==1 and members[0].membership_id==retained['member']
  assert members[0].item_type=='note' and members[0].item_id==seed['note'] and members[0].title==label+' linked note'
  subscription=app.subscriptions_db.get_subscription(registries['db.subscriptions']['id'])
  assert subscription['name']==label+' dormant feed' and subscription['source']=='https://example.invalid/'+label+'.xml'
  assert subscription['description']==label+' retained source' and not subscription['is_active'] and not subscription['auto_ingest']
  retained=registries['db.scheduled_tasks'];reminder=await app.scheduling_service.get_reminder(retained['id'])
  assert reminder.owner_id=='local' and not reminder.enabled and reminder.title==label+' disabled reminder'
  assert reminder.body==label+' retained body' and reminder.run_at==datetime.fromisoformat(retained['run_at'])
  evaluation=app.local_evaluation_service.get_evaluation(registries['db.evals']['id'])
  assert evaluation['name']==label+' retained evaluation' and evaluation['description']==label+' saved definition'
  assert evaluation['task_type']=='question_answer' and evaluation['dataset_id'] is None
  assert evaluation['config_data']=={'metrics':['accuracy'],'__tldw_eval_metadata__':{'fixture':label}}
  retained=registries['kanban.local'];kanban=app.local_kanban_service
  board=await kanban.get_board(retained['board']);column=await kanban.get_list(retained['column']);card=await kanban.get_card(retained['card'])
  assert board['name']==label+' board' and board['description']==label+' retained board'
  assert column['board_id']==board['id'] and column['name']=='Backlog'
  assert card['board_id']==board['id'] and card['list_id']==column['id'] and card['title']==label+' retained card'
  assert card['description']==label+' card bytes' and card['due_date'] is None
  retained=registries['runtime.event_state']
  events=app.event_state_repository.list_events(source_authority='local',stream_name='local_notifications')
  event=next(row for row in events if row['event_key']==retained['key'])
  assert event['event_id']==retained['event_id'] and event['payload_hash']==retained['hash'] and event['transport_type']=='local_producer'
  assert event['entity_ref']=={'type':'notification','id':seed['domains']['notification']['id']} and event['payload']=={'title':label+' retained event'}
  retained=registries['runtime.sync_state'];sync=app.sync_state_repository.get_sync_profile_state(**retained['key'])
  assert sync['last_error']==label+' retained offline status' and sync['updated_at']==retained['updated_at']
  assert sync['source_authority']=='local' and sync['server_profile_id'] is None and sync['authenticated_principal_id'] is None
  from tldw_chatbook.config import get_user_data_dir
  current_paths={'db.library_collections':collections.db.db_path,'db.workspaces':workspaces.db.db_path,'db.subscriptions':app.subscriptions_db.db_path,'db.scheduled_tasks':app.scheduling_service.db.db_path,'db.evals':app.local_evaluation_service.db.db_path,'kanban.local':kanban.db_path,'runtime.event_state':app.event_state_repository.db_path,'runtime.sync_state':app.sync_state_repository.db_path}
  assert all(Path(path).is_absolute() and Path(path).is_relative_to(get_user_data_dir()) and Path(path)!=Path(registries[owner]['path']) for owner,path in current_paths.items())
  assert core.get_note_by_id(seed['note'])['content']==label+' native note bytes'
  assert core.get_note_by_id(seed['deleted']) is None
  assert core.get_message_by_id(seed['message'])['content']==label+' message bytes'
  assert core.get_note_by_title('After capture '+label) is None
  other='beta' if label=='alpha' else 'alpha'
  assert core.get_note_by_title(other+' retained note') is None
  assert app.media_db.get_media_by_id(seed['media'])['content']==label+' media bytes'
  assert app.local_research_service.get_session(seed['research'])['query']==label+' research query'
  assert app.local_research_service.get_session(seed['deleted_research']) is None
  domains=seed['domains'];writing=app.local_writing_service
  assert writing is not None and writing.db_path!=Path(domains['writing']['path'])
  project=writing.get_project(domains['writing']['project'])
  chapter=writing.get_chapter(domains['writing']['chapter'])
  scene=writing.get_scene(domains['writing']['scene'])
  version=writing.get_version('scene',scene['id'],domains['writing']['version_number'])
  assert project['title']==label+' writing' and chapter['project_id']==project['id']
  assert scene['chapter_id']==chapter['id'] and scene['project_id']==project['id']
  assert scene['content_markdown']==label+' revised scene'
  assert version['id']==domains['writing']['version'] and version['label']=='before edit'
  assert version['payload']['content_markdown']==label+' original scene'
  assert version['payload']['chapter_id']==chapter['id'] and version['payload']['project_id']==project['id']
  study=app.local_study_service;quiz_service=app.local_quiz_service
  assert study.db is core and quiz_service.db is core
  deck=study.get_deck(domains['study']['deck']);card=study.get_flashcard(domains['study']['card'])
  assert deck['name']==label+' study' and deck['card_count']==1
  assert card['deck_id']==deck['id'] and card['front']==label+' question' and card['back']==label+' answer'
  assert card['tags']=='retained '+label and json.loads(card['metadata'])=={'notes':label+' study note'}
  quiz=quiz_service.get_quiz(domains['quiz']['quiz'])
  completed=quiz_service.get_attempt(domains['quiz']['attempt'],include_questions=True,include_answers=True)
  assert quiz['name']==label+' quiz' and quiz['total_questions']==1
  assert completed['quiz_id']==quiz['id'] and completed['completed_at']==datetime.fromisoformat(domains['quiz']['completed_at'])
  assert completed['score']==completed['total_possible']==2
  assert len(completed['questions'])==len(completed['answers'])==1
  question=completed['questions'][0];answer=completed['answers'][0]
  assert question['id']==answer['question_id']==domains['quiz']['question']
  assert question['question_text']==label+' retained answer?' and question['correct_answer']==label
  assert answer['user_answer']==label and answer['is_correct'] is True and answer['points_awarded']==2
  assert Path(app.client_notifications_db.db_path)!=Path(domains['notification']['path'])
  notification=app.client_notifications_db.get_notification(domains['notification']['id'])
  assert notification['title']==label+' completed quiz' and notification['message']==label+' durable completion'
  assert notification['source_backend']=='local' and notification['source_entity_kind']=='study_quiz_attempt'
  assert notification['source_entity_id']==completed['id']
  assert notification['payload']=={'quiz_id':quiz['id'],'attempt_id':completed['id']}
  assert notification['is_read'] and notification['is_dismissed']
  assert notification['read_at']==domains['notification']['read_at'] and notification['dismissed_at']==domains['notification']['dismissed_at']
  for original in ('alpha','beta'):
   identity=json.loads((fixture/(original+'-seed.json')).read_text())
   assert app.prompts_db.get_prompt_by_id(identity['prompt'])['user_prompt']==original+' prompt bytes'
  job=app.library_ingest_jobs.get_job('ingest-job-1')
  assert job is not None and job.state==IngestJobState.FAILED
  assert job.error=='Interrupted by app restart' and not job.permanent
  assert job.source_path==str(fixture/(label+'-input.txt'))
  created=core.add_note('Restored ordinary write '+label,'Fresh installation '+label)
  row=core.get_note_by_id(created)
  assert row['content']=='Fresh installation '+label and row['client_id']==app.client_id
 assert not blocked_attempts(),blocked_attempts()
 print('RESTORED_PROFILE_OPENED',label,flush=True)
asyncio.run(main())
"""


_RESTORE_ISOLATED = "".join(
    (
        _PLAN_ISOLATED,
        r"""
import hashlib,sqlite3,stat,subprocess
from contextlib import closing
from tldw_chatbook.Utils.platform_files import os as platform_os
from tldw_chatbook.Backup_Recovery.isolated_restore import restore_isolated,_launch_descriptor
from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService
selected=dict(plan.restore)
source_paths=[fixture/label/'config.toml' for label in ('alpha','beta')]
source_paths += [fixture/label/'custom'/leaf for label in ('alpha','beta') for leaf in ('notes.db','media.db','research.db')]
source_paths.append(fixture/'shared'/'prompts.db')
source_paths += [Path(json.loads((fixture/(label+'-seed.json')).read_text())['notes_files']['path']) for label in ('alpha','beta')]
source_hashes={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths}
control=fixture/'restore-home'/'control'
first=restore_isolated(archive,plan,control,threading.Event())
assert all(path.is_file() for key,path in plan.restore if key in {row.logical_id for row in doc.files})
planned_metadata={key:(desired,applied) for key,desired,applied in plan.metadata}
for row in doc.directories:
 if row.synthetic:continue
 desired,applied=planned_metadata[row.logical_id]
 assert desired==row.metadata
 assert applied.mode==0o700 and applied.mtime_ns==desired.mtime_ns
 assert ('metadata_normalized:'+row.logical_id in plan.issues)==(desired!=applied)
 info=platform_os.stat(selected[row.logical_id],follow_symlinks=False)
 assert stat.S_ISDIR(info.st_mode)
 assert stat.S_IMODE(info.st_mode)==applied.mode
 assert info.st_mtime_ns==desired.mtime_ns,(row.logical_id,info.st_mtime_ns,desired.mtime_ns)
service=RecoveryService(control)
try:
 rows=service.profiles()
 assert len(rows)==2 and first in {row['profile_id'] for row in rows}
 assert all(row['status']=='restoration_validated' and row['needs_setup'] and row['requirements_checked'] for row in rows)
 assert all({'notes.file_notes','notes.sync_bindings'}<=set(row['pending_owners']) for row in rows)
 assert len({row['generation'] for row in rows})==1
 installed={}
 for row in rows:
  entry=_launch_descriptor(row['profile_id'],control)
  profile=entry.source_profile
  def path_for(owner):
   matches=[item for item in doc.files if item.owner_id==owner and item.logical_id.startswith('profile:'+profile+':')]
   assert len(matches)==1,(owner,matches)
   return selected[matches[0].logical_id]
  core=path_for('db.chachanotes.primary')
  with closing(sqlite3.connect(core.as_uri()+'?mode=ro',uri=True)) as db:
   labels=[label for label in ('alpha','beta') if db.execute('SELECT 1 FROM notes WHERE id=?',(json.loads((fixture/(label+'-seed.json')).read_text())['note'],)).fetchone()]
   assert len(labels)==1,labels
   label=labels[0];seed=json.loads((fixture/(label+'-seed.json')).read_text())
   for owner,expected_file in seed['durable_files'].items():
    payload=next(item for item in doc.files if item.owner_id==owner and item.logical_id.startswith('profile:'+profile+':'))
    assert selected[payload.logical_id].read_bytes()==bytes.fromhex(expected_file['hex'])
   assert db.execute('SELECT content,deleted FROM notes WHERE id=?',(seed['deleted'],)).fetchone()==('Retained soft deletion '+label,1)
   assert db.execute('SELECT 1 FROM notes WHERE title=?',('After capture '+label,)).fetchone() is None
  with closing(sqlite3.connect(path_for('research.local').as_uri()+'?mode=ro',uri=True)) as db:
   assert db.execute('SELECT deleted FROM research_sessions WHERE id=?',(seed['deleted_research'],)).fetchone()==(1,)
  with closing(sqlite3.connect(path_for('db.library_ingest_jobs').as_uri()+'?mode=ro',uri=True)) as db:
   assert db.execute('SELECT job_id,state FROM ingest_jobs').fetchall()==[('ingest-job-1','queued')]
  skill_root=selected[f'profile:{profile}:skills']
  skill=seed['local_content']['skill']
  assert all((skill_root/relative).read_bytes()==bytes.fromhex(hex_data) for relative,hex_data in skill['files'].items())
  archives=selected[f'profile:{profile}:chatbooks.archives']
  book=seed['local_content']['book']
  assert hashlib.sha256((archives/Path(book['path']).name).read_bytes()).hexdigest()==book['digest']
  empty=archives/Path(seed['empty']).relative_to(Path(book['path']).parent)
  assert empty.is_dir() and not list(empty.iterdir())
  installed[entry.profile_id]={'label':label,'installation_id':entry.installation_id,'config':entry.config,'core':str(core),'media':str(path_for('db.media.primary')),'prompts':str(path_for('db.prompts.primary')),'skills':str(skill_root),'archives':str(archives),'replica':str(path_for('notes.file_notes'))}
 assert len({row['installation_id'] for row in installed.values()})==2
 assert len({row['core'] for row in installed.values()})==2
 assert len({row['prompts'] for row in installed.values()})==1
 for row in installed.values():row['package']=str(Path(tldw_chatbook.__file__).resolve())
 prompts=Path(next(iter(installed.values()))['prompts'])
 assert prompts.stat().st_ino!=(fixture/'shared'/'prompts.db').stat().st_ino
 (fixture/'stage2-installed.json').write_text(json.dumps(installed,indent=2))
 print('TWO_PROFILE_RESTORATION_VALIDATED',flush=True)
 original_call=subprocess.call
 def headless(argv,**kwargs):
  profile=argv[argv.index('--recovery-profile')+1]
  output_path=fixture/('stage2-open-'+installed[profile]['label']+'.log')
  with output_path.open('w') as output:
   reader='import sys;sys.path.append('+repr(os.environ['ROUNDTRIP_TEST_ROOT'])+')\n'+OPEN_CHILD
   result=subprocess.run([sys.executable,'-c',reader,*argv[4:],str(fixture)],**kwargs,stdout=output,stderr=subprocess.STDOUT,text=True,timeout=135 if sys.platform=='win32' else 45)
  assert result.returncode==0,output_path.read_text()[-14000:]
  return result.returncode
 subprocess.call=headless
 try:
  for row in rows:
   operation=service.start_open_profile(row['profile_id'])
   state=service.wait(operation,timeout=150 if sys.platform=='win32' else 50)
   assert state['state']=='succeeded',dict(state)
   assert state['result']['opened_successfully'] and state['result']['needs_setup'],dict(state)
 finally:subprocess.call=original_call
 assert all(row['needs_setup'] and row['status']=='restoration_validated' for row in service.profiles())
 assert all({'notes.file_notes','notes.sync_bindings'}<=set(row['pending_owners']) for row in service.profiles())
finally:service.close()
assert source_hashes=={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths}
for label in ('alpha','beta'):
 seed=json.loads((fixture/(label+'-seed.json')).read_text())
 assert all(Path(row['path']).read_bytes()==bytes.fromhex(row['hex']) for row in seed['durable_files'].values())
 assert Path(seed['config_history']['path']).read_bytes()==bytes.fromhex(seed['config_history']['hex'])
 local=seed['local_content'];skill=local['skill']
 assert all((Path(skill['root'])/relative).read_bytes()==bytes.fromhex(hex_data) for relative,hex_data in skill['files'].items())
 assert hashlib.sha256(Path(local['book']['path']).read_bytes()).hexdigest()==local['book']['digest']
 assert Path(local['registry']).read_bytes()==bytes.fromhex((fixture/'chatbooks-registry-before.hex').read_text())
 notes=seed['notes_files']
 assert hashlib.sha256(Path(notes['path']).read_bytes()).hexdigest()==notes['source_sha256']
 assert (Path(notes['root'])/'linked.md').read_bytes()==bytes.fromhex(notes['current'])
 assert not (Path(notes['root'])/'deleted.md').exists()
assert not blocked_attempts(),blocked_attempts()
print('TWO_PROFILE_RESTORED_AND_OPENED',flush=True)
""",
    )
)


# TASK-41116 (round 30): 2x its slowest measured run, 299 s (setup 141 s + call
# 158 s at load 72-98); the job's 300 s per-test limit cut it off there.
@pytest.mark.timeout(600)
def test_two_captured_profiles_restore_and_open_with_native_content(
    tmp_path, native_package
):
    """Stage2b executes and opens the finite cohort without approving owners."""
    root, environment = _capture_two_profiles(tmp_path, native_package)
    environment = _isolated_environment(root, environment)
    script = "OPEN_CHILD=" + repr(_OPEN_RESTORED) + "\n" + _RESTORE_ISOLATED
    assert "TWO_PROFILE_RESTORED_AND_OPENED" in _run_profile_child(
        root, "stage2-restore", script, environment, timeout=75
    )


# TASK-39116 review r13b-rev1: Actor Pack persona images (persona.actor_packs)
# survive a real capture, archive, isolated restore and publication.
_ACTOR_PRIVATE = r"""
import asyncio,hashlib,json,os,sqlite3,sys,threading
from pathlib import Path
from Tests.network_guard import install,blocked_attempts
install()
for name in ('sounddevice','pyaudio'):sys.modules[name]=None
import keyring
from keyring.backends.null import Keyring
keyring.set_keyring(Keyring())
fixture=Path(os.environ['ACTOR_PACK_FIXTURE'])
selector=Path(os.environ['TLDW_CONFIG_PATH'])
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
"""

_ACTOR_SEED = (
    _ACTOR_PRIVATE
    + r"""
from tldw_chatbook.app import TldwCli
from tldw_chatbook.config import get_user_data_dir
from tldw_chatbook.Persona_Visual.publication import publish_persona_visual
from tldw_chatbook.Persona_Visual.repository import PersonaVisualRepository
from Tests.Persona_Visual.test_persona_visual_publication import _snapshot
async def main():
 app=TldwCli()
 try:
  db=app.chachanotes_db;root=get_user_data_dir();source=fixture/'persona-source';source.mkdir()
  publish_persona_visual(PersonaVisualRepository(db),_snapshot(source),source_root=source,profile_root=root,authority_guard=lambda:True)
  runtime=root/'actor_packs'/('a'*64)/'persona-runtime';runtime.mkdir(parents=True)
  # Actor Pack activation's stored shape: the asset rows name actor_packs/ files.
  with db.transaction() as cursor:
   for row_id,relpath in cursor.execute('SELECT id,storage_relpath FROM persona_visual_assets').fetchall():
    moved=runtime.relative_to(root).as_posix()+'/asset-%04d.png'%row_id
    (root/relpath).rename(root/moved)
    cursor.execute('UPDATE persona_visual_assets SET storage_relpath=? WHERE id=?',(moved,row_id))
  (runtime/'manifest.json').write_text('{"assets":[]}')
  files={path.relative_to(root).as_posix():digest(path) for path in (root/'actor_packs').rglob('*') if path.is_file()}
  assert len(files)==2,files
  (fixture/'actor-seed.json').write_text(json.dumps({'user_root':str(root),'files':files,'config_hex':selector.read_bytes().hex()},indent=2))
  assert not blocked_attempts(),blocked_attempts()
 finally:
  await app._shutdown_app_owned_lifecycles();await app.tts_service.close();await app.tts_service.wait_closed()
asyncio.run(main())
"""
)

_ACTOR_CAPTURE = (
    _ACTOR_PRIVATE
    + r"""
from tldw_chatbook.app import TldwCli
from tldw_chatbook.Backup_Recovery.capture_service import preview_capture,capture
from tldw_chatbook.Backup_Recovery.archive_writer import write_archive
from tldw_chatbook.Backup_Recovery.runtime_maintenance import monitor_app
from tldw_chatbook.Backup_Recovery import storage_admission
from tldw_chatbook.config import get_user_data_dir
async def main():
 app=TldwCli();monitoring=asyncio.create_task(monitor_app(app))
 cancel=threading.Event();watchdog=asyncio.get_running_loop().call_later(150,cancel.set)
 try:
  seed=json.loads((fixture/'actor-seed.json').read_text());source_root=get_user_data_dir()
  options={'staging_parent':fixture,'temporary_media':False};preview=preview_capture((selector,),options=options)
  blocking=[(item.owner,str(item.path),item.status) for item in preview.items if item.owner=='unknown' or item.status in {'unsupported','unavailable','missing_required'}]
  assert preview.complete,(preview.issues,blocking)
  owned={item.path.relative_to(source_root).as_posix():item.status for item in preview.items if item.owner=='persona.actor_packs' and item.path is not None and item.path.is_file()}
  assert owned=={relative:'included' for relative in seed['files']},owned
  destination=fixture/'actor.tldw-backup.zip'
  captured=await asyncio.to_thread(capture,(selector,),preview.scope_digest,destination,options=options,cancel=cancel)
  async with asyncio.timeout(10):
   while storage_admission._pause is not None or app._backup_runtime_maintenance is not None:await asyncio.sleep(.01)
  assert captured.inventory.complete
  manifest=json.loads(captured.manifest_bytes);source={item.logical_id:item for item in captured.inventory.items}
  rows=[row for row in manifest['files'] if row['owner_id']=='persona.actor_packs']
  assert {source[row['logical_id']].path.relative_to(source_root).as_posix():row['sha256'] for row in rows}==seed['files']
  assert all(digest(captured.root/row['payload'])==row['sha256'] for row in rows)
  await asyncio.to_thread(write_archive,captured,destination,password=None,cancel=cancel)
  mapping={};selected=fixture/'restore-destinations'
  for row in manifest['directories']:
   if row['parent_id'] is not None:continue
   key=row['logical_id'];member=next((entry for entry in manifest['files'] if entry['root_id']==key),None)
   original=source[key].path if key in source else source[member['logical_id']].path.parent
   owner=member['owner_id'] if row.get('synthetic') else source[key].owner
   if owner=='eval.definitions':target=selected/'inactive-eval'
   elif original==source_root or source_root in original.parents:target=selected/'data'/'restored-actor'/original.relative_to(source_root)
   elif original==selector.parent:target=selected/'config'
   elif original==selector.parent/'custom':target=selected/'custom'
   else:
    assert owner=='persona.visual_identity_builtin',(key,owner,str(original))
    target=selected/'inactive-builtin'
   mapping[key]=str(target)
  assert len(manifest['profile_ids'])==1
  profile=manifest['profile_ids'][0];mapping['profile:'+profile+':paths.data_dir']=str(selected/'data')
  (fixture/'actor-restore-input.json').write_text(json.dumps({'archive':str(destination),'mapping':mapping,'source_profile':profile},indent=2))
  assert {relative:digest(source_root/relative) for relative in seed['files']}==seed['files']
  assert selector.read_bytes().hex()==seed['config_hex'] and not blocked_attempts(),blocked_attempts()
 finally:
  cancel.set();watchdog.cancel();monitoring.cancel();await asyncio.gather(monitoring,return_exceptions=True)
  await app._shutdown_app_owned_lifecycles();await app.tts_service.close();await app.tts_service.wait_closed()
asyncio.run(main())
"""
)

_ACTOR_RESTORE = (
    _ACTOR_PRIVATE
    + r"""
from tldw_chatbook.Backup_Recovery.archive_reader import acquire,verify_sealed
from tldw_chatbook.Backup_Recovery.limits import ArchiveLimits
from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore
from tldw_chatbook.Backup_Recovery.isolated_restore import restore_isolated
receipt=json.loads((fixture/'actor-restore-input.json').read_text())
archive=acquire(Path(receipt['archive']),fixture/'actor-acquired',ArchiveLimits(),None,threading.Event())
assert verify_sealed(archive).consistency=='coherent'
plan=plan_restore(archive,mode='isolated',destinations={key:Path(path) for key,path in receipt['mapping'].items()},target=None,profile_names={receipt['source_profile']:'restored-actor'})
profile=restore_isolated(archive,plan,fixture/'actor-control',threading.Event())
(fixture/'actor-restored.json').write_text(json.dumps({'profile':profile}))
assert not blocked_attempts(),blocked_attempts()
"""
)

_ACTOR_READ = (
    _ACTOR_PRIVATE
    + r"""
from tldw_chatbook.Backup_Recovery.isolated_restore import select_profile
restored=json.loads((fixture/'actor-restored.json').read_text());select_profile(restored['profile'],fixture/'actor-control')
from tldw_chatbook.config import get_user_data_dir,get_chachanotes_db_path
seed=json.loads((fixture/'actor-seed.json').read_text());user_root=get_user_data_dir()
assert user_root!=Path(seed['user_root'])
restored_files={relative:digest(user_root/relative) for relative in seed['files']}
connection=sqlite3.connect(get_chachanotes_db_path().as_uri()+'?mode=ro',uri=True)
try:rows=connection.execute('SELECT storage_relpath,bytes,sha256 FROM persona_visual_assets').fetchall()
finally:connection.close()
assert rows and all(relpath.startswith('actor_packs/') and (user_root/relpath).stat().st_size==size and digest(user_root/relpath)==sha for relpath,size,sha in rows),rows
source_files={relative:digest(Path(seed['user_root'])/relative) for relative in seed['files']}
(fixture/'actor-readback.json').write_text(json.dumps({'seed_files':seed['files'],'restored_files':restored_files,'source_files':source_files,'rows':rows,'blocked_network_attempts':len(blocked_attempts())},indent=2))
"""
)


def test_actor_pack_persona_images_survive_capture_and_isolated_restore(tmp_path):
    root = tmp_path.resolve()
    for name in ("home", "xdg-config", "xdg-data", "cache", "tmp", "profile"):
        (root / name).mkdir(mode=0o700)
    profile = root / "profile"
    (profile / "custom").mkdir(mode=0o700)
    (profile / "data").mkdir(mode=0o700)
    selector = profile / "config.toml"
    selector.write_text(
        '[general]\nusers_name="default_user"\ndefault_tab="settings"\n'
        "[first_run]\nsetup_completed=true\n[splash_screen]\nenabled=false\n"
        "[AppRAGSearchConfig.rag.indexing]\nenabled=false\n"
        f"[paths]\ndata_dir={json.dumps(str(profile / 'data'))}\n[database]\n"
        + "".join(
            f"{key}={json.dumps(str(profile / 'custom' / leaf))}\n"
            for key, leaf in (
                ("chachanotes_db_path", "notes.db"),
                ("media_db_path", "media.db"),
                ("prompts_db_path", "prompts.db"),
            )
        ),
        encoding="utf-8",
    )
    selector.chmod(0o600)
    environment = _base_child_environment()
    environment.update(
        HOME=str(root / "home"),
        USERPROFILE=str(root / "home"),
        XDG_CONFIG_HOME=str(root / "xdg-config"),
        XDG_DATA_HOME=str(root / "xdg-data"),
        XDG_CACHE_HOME=str(root / "cache"),
        TMPDIR=str(root / "tmp"),
        TLDW_CONFIG_PATH=str(selector),
        ACTOR_PACK_FIXTURE=str(root),
        PYTHON_KEYRING_BACKEND="keyring.backends.null.Keyring",
        TLDW_TEST_MODE="1",
        TLDW_DISABLE_CONFIG_WATCH="1",
        PYTHONPATH=str(Path(__file__).resolve().parents[2]),
    )
    _run_profile_child(root, "actor-seed", _ACTOR_SEED, environment, timeout=180)
    _run_profile_child(root, "actor-capture", _ACTOR_CAPTURE, environment, timeout=180)
    restored_environment = _isolated_environment(root, environment)
    for name, script in (
        ("actor-restore", _ACTOR_RESTORE),
        ("actor-read", _ACTOR_READ),
    ):
        _run_profile_child(root, name, script, restored_environment, timeout=180)
    evidence = json.loads((root / "actor-readback.json").read_text())
    assert evidence["restored_files"] == evidence["seed_files"]
    assert evidence["source_files"] == evidence["seed_files"]
    assert evidence["rows"] and evidence["blocked_network_attempts"] == 0
