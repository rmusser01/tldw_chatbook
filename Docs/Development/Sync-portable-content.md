# Portable content in Chatbook and tldw_server

The release target is a user opening the same authored records and kept files in either product. This inventory covers the installed Chatbook storage owners. It records the current qualification of the requested families and identifies stores that need field-level mapping. Backup coverage alone cannot establish two-way Sync support.

## Product paths and qualification

| Family | Chatbook product path | Companion product path and open qualification |
| --- | --- | --- |
| Database Notes | Settings enables the selected library. A manual run links two populated libraries, holds same-ID collisions for review and resumes after interruption. | The native Notes API and Chatbook Library exchange creates, edits, Trash and restores. Confirmed permanent deletion reaches returning devices and survives an older backup through the home’s independent ledger. [Notes qualification](../../Tests/Sync_Interop/test_settings_database_notes_companion.py) · [Backup and offline deletion](../../Tests/Sync_Interop/test_notes_delete_forever_companion.py) |
| Chat and personas | Settings selects conversations and messages. Selecting original attachments adds named files and ordered images. Console publishes an ordinary deletion after its Undo window closes. | Native Chat routes exchange histories and attachments with Chatbook. Coverage includes an offline restart, independent same-ID histories and reading exact file bytes on another installation. Persona definitions and assets still need portable ownership. [Paired Chat](../../Tests/Sync_Interop/test_settings_chat_companion.py) · [Paired files](../../Tests/Sync_Interop/test_settings_binary_companion.py) |
| Media originals | Library Media imports and retains selected original files. Settings enables this library separately. | Native Media ingest, download and Chatbook’s offline reader exchange original bytes and names. Replacement preserves record identity. Unmanaged references and derivatives still require their own mapping. [Media qualification](../../Tests/Sync_Interop/test_settings_binary_companion.py) |
| Collections and Reading List | Settings selects bookmarks and then Reading List content per device. Library Collections reads and edits the synced entries and opens kept files offline. | The native Reading List exchanges bookmarks, highlights and annotations, saved searches, scoped Note and Media links, and explicitly kept files in both directions. Legacy named collections have a complete JSON export. Live sync of those containers and their memberships remains open. [Reading List guide](Reading-List-sync.md) · [Paired content tests](../../Tests/Sync_Interop/test_reading_content_live.py) |
| Prompts and recipes | [PromptsDatabase](../../tldw_chatbook/DB/Prompts_DB.py) and the [local service](../../tldw_chatbook/Prompt_Management/local_prompt_service.py) own identifiers, versions, authored bodies, keywords and lifecycle. | Server prompts and Prompt Studio routes persist different prompt-related entities. The negotiated Sync domain list has no prompts family. Verify system/user text, null/empty values, ordering and restore under a versioned contract. TASK-1602.15. |
| Workspaces | [Registry](../../tldw_chatbook/Workspaces/registry_service.py), [WorkspaceDB](../../tldw_chatbook/DB/Workspace_DB.py) and the [Research Workspace controller](../../tldw_chatbook/Research_Workspace/controller.py) own distinct state. | Server workspaces, memberships and Research Workspace routes own separate resources. `workspaces.workspace` and `workspaces.source_ref` establish only part of the mapping. Verify source order, user-authored records, archive/restore and local path rebinding. TASK-1602.16. |

## Installed owners

“Portable” puts authored records in scope. “Mixed” calls for separating authored records from machine settings, credentials or disposable data within the same owner. “Derived” entries can be rebuilt. “Device” entries contain local state or authority. “Review” identifies an unresolved product mapping or retention choice. Each row describes scope. Only the qualification above establishes any live transfer. TASK-1602.11 tracks remaining field-level mappings and companion tickets.

| Assessment | Installed owners | Records to carry or evidence required |
| --- | --- | --- |
| Mixed | `config`, `config.history`, `ui.state`, `tamagotchi.config`, `citations.records_choice` | Separate authored settings from credentials, local paths, per-device controls and historical copies of those settings. |
| Portable | `ui.themes`, `notes.templates` | User-created themes and templates need stable identities and exact text. |
| Device | `ui.emoji_recents`, `runtime.source_state`, `notes.sync_bindings`, `notes.sync_state`, `runtime.sync_state` | Device recency, selected source, account binding, receipts and dispatch state stay scoped to their owning replica. |
| Mixed | `db.chachanotes.primary`, `db.guardian`, `db.dreams` | Enumerate authored records and relations separately from generated and recovery state in these databases. |
| Portable | `study.local`, `quiz.local`, `notes.file_notes` | Retain learning material, progress and file-authored Notes. Database Notes qualification covers only database-backed rows. |
| Portable | `chat.attachments`, `personas`, `persona.assets`, `persona.actor_packs`, `persona.visual_identity`, `recovered.media` | Preserve user-owned records, actually retained bytes, exact relationship identity and lifecycle. |
| Derived | `persona.visual_identity_builtin` | Resolve built-in definitions by their installed version. Check for overrides in user-owned assets. |
| Portable | `chat.dictionaries`, `chat.dictionary_history`, `feedback` | Preserve definitions, retained authored revisions and saved feedback. |
| Mixed | `chat.rag_context` | Separate user-chosen references and annotations from retrieval results. |
| Mixed | `db.media.primary`, `db.library_collections` | Map catalog, originals, collection memberships, captures, highlights and offline copies by their actual product owners. |
| Device | `db.library_ingest_jobs` | Queue leases, retry state and host-specific work are local. Accepted outputs belong to their product owners. |
| Portable | `db.prompts.primary`, `chat.prompts`, `chat.prompt_history`, `chat.grammars` | Preserve definitions, distinct lanes, assets, retained history and grammars. |
| Mixed | `db.workspaces`, `workspaces.change_tracking`, `db.agent_runs`, `agents.history` | Map authored workspace history and saved agent artifacts separately from local worktrees, credentials, processes and approvals. |
| Portable | `kanban.local`, `research.local`, `writing.local` | Boards, research results and manuscripts need product identifiers, order, linked evidence and retained file contents. |
| Mixed | `db.subscriptions`, `subscriptions.assets` | Preserve subscriptions, saved briefings and audio. Separate credentials and temporary fetch state. |
| Portable | `eval.definitions` | Preserve user-defined evaluation inputs and configuration. |
| Mixed | `db.evals`, `db.scheduled_tasks` | Preserve saved results and authored schedule definitions. Applying remote content must not start evaluations or scheduled executions. |
| Device | `notifications.client`, `runtime.event_state`, `mcp.permissions`, `hooks.permissions` | Local notifications, delivery offsets and permission grants belong to the installation. |
| Mixed | `mcp.local`, `mcp.targets`, `mcp.context`, `mcp.history`, `skills`, `plugins` | Inventory authored definitions, documents and saved outputs separately from executable installation, authorization, credentials and local paths. |
| Portable | `rag.definitions`, `chunking.templates`, `tokenizers.custom` | User-authored retrieval definitions, tokenizer files and templates require portable formats. |
| Derived | `rag.projections`, `db.rag_indexing`, `db.workspace_project_index`, `cache.model_catalog` | Rebuild indexes, catalog caches and projections from owning data. |
| Mixed | `audio.history`, `tts.voices`, `tts.profile_store`, `tts.references` | Bind saved audio and user-created voice definitions to their files. Separate local provider/runtime configuration. |
| Mixed | `generation.assets`, `generation.styles` | Preserve authored styles and kept generated or edited assets. Resolve temporary output lifetime at the owning service. |
| Mixed | `chatbooks.registry`, `chatbooks.archives` | Preserve saved archives; reconstruct device paths and map archive entries independently from live object identities. |
| Review | `models.artifacts`, `external.files`, `collections.archives` | Reading List exchanges the explicitly kept file for each selected article. Other retained assets and external files still need an owning product and a transfer contract. |
| Mixed | `personal_context.repository` | Use its encrypted, scoped product contract. Key custody, source authority and portable records require separate treatment. |
| Review | `personal_context.interview_drafts` | Local-only drafts have their own product rules. Determine which saved drafts the author intends to share under the encrypted scope. |
| Device | `actor_packs.import_staging`, `research.paste_staging`, `runtime.chatbook_scratch`, `runtime.instance_lock`, `runtime.config_lock`, `runtime.scheduler_heartbeat`, `runtime.crash_forensics`, `diagnostics.logs` | Temporary inputs, locks, diagnostics and process state stay local. Check the resulting accepted content at its owning product. |

Server-only authored capabilities also require an inventory. Prompt Studio projects/tests, research runs and workspace memberships are separate product records. The presence of a REST endpoint or a matching name provides a starting point for the mapping. Each still needs a versioned wire representation, authority for ordinary writes in both products and a real two-client qualification. [Delivery plan](../superpowers/plans/2026-12-01-production-sync-ownership.md) · [Installed owner registry](../../tldw_chatbook/Backup_Recovery/owner_registry.py) · [Selection groups](../../tldw_chatbook/Backup_Recovery/data_groups.py)
