# Portable content in Chatbook and tldw_server

The release target is a user opening the same authored records and kept files in either product. This inventory covers the installed Chatbook storage owners. It records the current qualification of the requested families and identifies stores that need field-level mapping. Backup coverage alone cannot establish two-way Sync support.

## Product paths and qualification

| Family | Chatbook product path | Companion product path and open qualification |
| --- | --- | --- |
| Database Notes | Settings enables the selected library. A manual or [opt-in background run](../../Tests/Sync_Interop/test_automatic_database_notes_live.py) links two populated libraries, holds same-ID collisions for review and resumes after interruption. | The native Notes API and Chatbook Library exchange creates, edits, Trash and restores. Confirmed permanent deletion reaches returning devices and survives an older backup through the home’s independent ledger. [Notes qualification](../../Tests/Sync_Interop/test_settings_database_notes_companion.py) · [Backup and offline deletion](../../Tests/Sync_Interop/test_notes_delete_forever_companion.py) |
| Chat and personas | Settings selects personal conversations and messages for manual or [automatic exchange](../../Tests/Sync_Interop/test_automatic_chat_live.py). Selecting original attachments adds named files and ordered images. Console publishes an ordinary deletion after its Undo window closes. | Native Chat routes exchange histories and attachments with Chatbook. Coverage includes an offline restart, independent same-ID histories and reading exact file bytes on another installation. Persona definitions and assets still need portable ownership. [Paired Chat](../../Tests/Sync_Interop/test_settings_chat_companion.py) · [Paired files](../../Tests/Sync_Interop/test_settings_binary_companion.py) |
| Media originals | Library Media imports and retains selected original files. Settings offers independent manual and [automatic file transfers](../../Tests/Sync_Interop/test_automatic_files_live.py). | Native Media ingest, download and Chatbook’s offline reader exchange original bytes and names. Replacement preserves record identity. Unmanaged references and derivatives still require their own mapping. [Media qualification](../../Tests/Sync_Interop/test_settings_binary_companion.py) |
| Reading List | Each device can [automatically sync](Reading-List-sync.md#automatic-reading-list-sync) bookmarks alone or include separately enabled Reading List content. Library Collections reads and edits the synced entries and opens kept files offline. | The native Reading List exchanges bookmarks, highlights and annotations, saved searches, scoped Note and Media links, and explicitly kept files in both directions. [Reading List guide](Reading-List-sync.md) · [Paired content tests](../../Tests/Sync_Interop/test_reading_content_live.py) · [Timer test](../../Tests/Sync_Interop/test_automatic_reading_live.py) |
| Named personal collections | Library Collections edits named collections and offers a reviewed copy from the original legacy library. Settings offers manual or [automatic personal collection sync](Personal-collections-sync.md#automatic-personal-collection-sync) per device. | The server web editor and authenticated personal collection API exchange names, descriptions, archive state and ordered mixed memberships, including unresolved labels. [Personal collections guide](Personal-collections-sync.md) · [Paired collection tests](../../Tests/Sync_Interop/test_personal_collections_live.py) |
| Prompts and recipes | Each installation can sync its native Prompt Library [automatically or on demand](Prompt-Library-sync.md#automatic-prompt-sync). Chatbook can open received text and recipes offline. | The server Home library exchanges current prompts, both recipe formats, exact stored definitions, keywords and recoverable Trash. Each product keeps its own retained history. [Prompt Library guide](Prompt-Library-sync.md) · [Paired tests](../../Tests/Sync_Interop/test_prompt_artifacts_live.py) |
| Named and Research workspaces | Settings and Local Research use the same WorkspaceDB registry. Separate consent exchanges owned workspace names, descriptions and archive state. [Automatic Research sync](Owned-workspace-sync.md#automatic-research-sync) runs the approved workspace selections in dependency order on each enrolled installation. | The authenticated server exposes the original workspace, including workspaces the owner shares. A separate selection exchanges Research source memberships, manual order and direct selection, including explicit empty. Quick Notes sync through canonical Notes and explicit workspace links. Workspace Chat sync covers separately enrolled conversations, reply graphs and Quick Note message references. A further opt-in adds ordered original files, recorded calls and results, and source-linked citation excerpts. Protected local traces stay private. [Studio sync](Owned-workspace-sync.md#research-studio-artifacts) exchanges saved summaries, reports, source comparisons, structured flashcards and quizzes. A separate [Studio files selection](Owned-workspace-sync.md#research-studio-files) exchanges saved audio, video, [editable workspace presentations](../../Tests/Sync_Interop/test_research_studio_project_live.py) with [linked images and narration](../../Tests/Sync_Interop/test_research_studio_deck_live.py), [version history and restore](../User_Guide/research_workspace.md#presentation-version-history), and generated images. Generator jobs and published Study records remain separate. [Chat tests](../../Tests/Sync_Interop/test_research_chat_live.py) [Quick Notes tests](../../Tests/Sync_Interop/test_workspace_quick_notes_live.py) [Workspace guide](Owned-workspace-sync.md) · [Workspace tests](../../Tests/Sync_Interop/test_owned_workspaces_live.py) · [Research source tests](../../Tests/Sync_Interop/test_research_workspace_sources_live.py) |

## Verifying all seven automatic selections together

Run the [combined timer test](../../Tests/Sync_Interop/test_automatic_libraries_live.py) from Chatbook with both projects’ dependencies installed. Use absolute paths to a Git checkout of the companion and its virtual environment. Both current dev branches require Python 3.12 or newer. Point to the interpreter inside the virtual environment even when it is a symlink.

```sh
TLDW_SYNC_SERVER_ROOT=/path/to/tldw_server \
TLDW_SYNC_SERVER_PYTHON=/path/to/tldw_server/.venv/bin/python \
python -m pytest -q Tests/Sync_Interop/test_automatic_libraries_live.py
```

For parallel local runs, start each pytest process with a private temporary directory, for example `TMPDIR="$(mktemp -d)" python -m pytest …`. A pending bootstrap marker in a shared temporary ancestor can block unrelated profiles. See [the storage guard incident](../../backlog/docs/lessons-testing-evidence.md#a-stale-bootstrap-creation-intent-in-the-shared-temp-dir-fails-every-later-test-run-task-45545-2026-12-12).

Without both variables the paired test cannot run. It starts a disposable authenticated server on loopback, uses temporary databases and isolates replica credentials from the OS keychain. A Textual harness mounts the production startup callback and 60-second interval with Settings closed. One device approves Notes, personal Chat with attachments, Media, Reading List with content, personal collections, prompts and Research.

The test reads both products through their native interfaces. It follows one Quick Note through Notes, Reading List and a mixed collection, checks the Media linked from a bookmark and Research source, and compares Chat attachments, Studio image bytes and both recipe formats. It blocks the client’s HTTP transport for an offline pass, closes and reopens the same stores, and checks independent edits while a conflicting recipe stays available for review. A later server edit must arrive on the next available interval without a manual run. A full pass can take several minutes. While a pass is running, Chatbook skips overlapping ticks.

The loopback home snapshots the server application and its packaged SQLite users schema. The Notes companion accepts both the single-file Sync router and the router package. For a focused check of native writes, run `python -m pytest -q Tests/Sync_Interop/test_notes_companion_conformance.py Tests/Sync_Interop/test_automatic_files_live.py` with the same environment variables. The file test checks that ingest retained the original before comparing the bytes in the two libraries. An assigned Media ID alone only proves that the server saved the record.

This samples one owner and one installation. The separate family tests above cover additional cases such as multi-device deletion, shared workspaces and artifact history.

### Verify interrupted Media enrollment

With the two companion environment variables above, run `python -m pytest -q Tests/Sync_Interop/test_automatic_files_live.py -k interrupted_media_enrollment`. The [interruption test](../../Tests/Sync_Interop/test_automatic_files_live.py) first blocks the enrollment request, then drops a successful HTTP reply. It checks the durable Chatbook profile, retries through Settings and checks the original bytes after a separate automatic approval. The [verification record](../superpowers/plans/2026-12-12-media-enrollment-recovery.md) covers the two-device setup as well.

### Profiling the background pass

With the same server variables set, pass `-p Tests.Sync_Interop.automatic_sync_profile` to pytest. For example, run

```sh
TLDW_SYNC_SERVER_ROOT=/path/to/tldw_server \
TLDW_SYNC_SERVER_PYTHON=/path/to/tldw_server/.venv/bin/python \
python -m pytest -q -p Tests.Sync_Interop.automatic_sync_profile Tests/Sync_Interop/test_automatic_libraries_live.py
```

The [profiler](../../Tests/Sync_Interop/automatic_sync_profile.py) reports elapsed seconds, enrollment reads and profile connection opens for each completed callback. The first row of each pass covers permanent Note deletions. The seven selected families follow in order. The four passes cover first exchange, disconnection, recovery and the next scheduled edit. Add callback times within each pass to exclude server startup, enrollment and time waiting for the timer.

On POSIX the profiler selects the shared private SQLite validation helper used by the app. A normal pytest run uses one-shot helpers and can take much longer. Both perform the private file checks. Compare the same mode and workload on both revisions. System load affects elapsed times. The [reader regressions](../../Tests/Sync_Interop/test_automatic_profile_reads.py) check connection counts and fresh reads without timing thresholds.

In the [December 11 paired measurements](../superpowers/plans/2026-12-11-background-sync-performance.md#paired-measurements), the four passes took 69.0 seconds of callback time before [scoped profile reads](../../backlog/decisions/397-scoped-sync-profile-reads.md) and 35.4 seconds after. A repeat with the opt-in profiler confirmed 2,731 fresh enrollment reads using 122 profile connections. This is a small one-device sample, and larger libraries, file sizes and server latency will affect the time.

### Sustained editing across multiple pages

To run the [populated library scenario](../../Tests/Sync_Interop/test_automatic_libraries_live.py) alone, use the same server checkout and Python environment for both measurements.

```sh
TLDW_SYNC_SUSTAINED=1 \
TLDW_SYNC_SERVER_ROOT=/path/to/tldw_server \
TLDW_SYNC_SERVER_PYTHON=/path/to/tldw_server/.venv/bin/python \
python -m pytest -q -p Tests.Sync_Interop.automatic_sync_profile \
  Tests/Sync_Interop/test_automatic_libraries_live.py -k sustained
```

The server starts with 201 prompts and Chatbook starts with one recipe. The first timer pass exchanges those records alongside Notes, Chat attachments, Media, Reading List, personal collections and Research. Each of the next three intervals carries independent edits from both prompt editors, a Chatbook Note edit and a server workspace edit. The test compares the complete list of prompt UUIDs in both databases after each pass. A final quiet interval must leave versions unchanged and report zero transfers and holds. Allow several minutes for the real timer.

See [measurements and limits](../superpowers/plans/2026-12-12-sustained-background-sync.md#measurements) and [the page checks](../../backlog/decisions/398-unchanged-prompt-pages.md). Only the Prompt Library is populated beyond a page in this scenario.

### Multi-device stress tests

Run the [paired stress tests](../../Tests/Sync_Interop/test_multi_device_stress_live.py) from Chatbook with both projects' dependencies installed.

```sh
TLDW_SYNC_STRESS=1 \
TLDW_SYNC_SERVER_ROOT=/path/to/tldw_server \
TLDW_SYNC_SERVER_PYTHON=/path/to/tldw_server/.venv/bin/python \
python -m pytest -q Tests/Sync_Interop/test_multi_device_stress_live.py
```

Each scenario starts an authenticated loopback server and two independent file-backed installations with distinct device IDs on the same dataset. The prompt scenario synchronizes two writes to the same revision, checks the review on the losing device, then exchanges independent edits. The Media scenario interrupts both directions after four 64 KiB chunks, reopens the devices offline and checks the exact remaining byte offsets on reconnect. It also drops a successful write reply, retries, and verifies the complete library through the native readers before and after an idle replay.

The Media fixture sets a 16 MiB per-file limit. Check the [home configuration](Sync-v2-client.md) before trying larger files. See [workload and limitations](../superpowers/plans/2026-12-12-multi-device-sync-stress.md#workload).

### Seven-family conflicts and cold recovery

Run the [recovery scenarios](../../Tests/Sync_Interop/test_seven_family_recovery_live.py) against a local server checkout. The fixture creates its own disposable home and two Chatbook installations.

```sh
TLDW_SYNC_STRESS=1 \
TLDW_SYNC_SERVER_ROOT=/path/to/tldw_server \
TLDW_SYNC_SERVER_PYTHON=/path/to/tldw_server/.venv/bin/python \
python -m pytest -q Tests/Sync_Interop/test_seven_family_recovery_live.py
```

The tests exercise concurrent Trash and archive changes, peer restores, Chat Undo, offline deletes competing with edits, and a cold rollback of the home at its original address. They call the production automatic polling methods directly to control when each device reconnects.

The rollback test keeps the Notes deletion ledger and its binding outside the backup. Keep that authority available during recovery. A missing ledger must pause Notes sync. Recover the current home and its sync history before resolving differences against an older backup. The [test plan and results](../superpowers/plans/2026-12-12-seven-family-recovery.md) describe which records are checked.

### Settings recovery qualification

Use the same three environment variables above with `python -m pytest -q Tests/Sync_Interop/test_settings_sync_recovery_live.py`. The [two-device scenarios](../../Tests/Sync_Interop/test_settings_sync_recovery_live.py) race edits to the same records by holding one device offline. One chooses home versions through mounted Settings. The other keeps the offline changes through the same owner services. Both check subsequent edits from each installation against the home and peer, including file and attachment bytes. Research uses workspace metadata and Chat uses conversation titles. See [ADR-399](../../backlog/decisions/399-settings-sync-recovery.md) for limits.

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
