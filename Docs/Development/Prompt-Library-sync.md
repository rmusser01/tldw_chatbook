# Sync saved prompts and recipes

Open **Library → Prompts** in Chatbook or **Prompts → Home library** in the server web client to read a synced prompt. Each product uses its own Prompt Library. Chatbook can reopen received prompts and recipes offline.

## Link a Chatbook device

1. Activate your personal home server in the Default workspace and enroll the device in Manual Sync.
2. Open **Settings → Overview → Prompts and recipes…** and confirm **Enable prompts and recipes**. This grants the selected home access to saved prompt text and recipe definitions from this library.
3. Open the same control and choose **Sync prompts and recipes**. The first exchange includes existing records from both libraries. Repeat after editing in either product or reconnecting an offline device.

Both products must support `prompt_artifacts_v1`. Each installation selects this family separately. Moving a backup to a new installation requires fresh consent before it can exchange records.

## What travels

Each saved prompt or recipe keeps its UUID, name, author, details, system and user text, keyword membership, artifact type, format, schema version, exact stored definition and Trash state. The exchange preserves blank and unset fields, Unicode, line breaks and block order. One artifact can contain up to 8 MiB of encoded data.

Chatbook authors block recipes. The server also authors single-text recipes. Both formats use schema version 2. Open a received recipe in either library to read its saved text or edit its name, author, details and keywords. Use the originating editor to change the definition. Values supplied for a run stay outside the library record.

Trash and restore travel with the same UUID. Restoring an older native version creates a current edit that can be synced. Each product keeps its own retained version history. Prompt collections, mix-ins, grammars, template files and Prompt Studio projects and tests have separate owners.

## Review a difference

Open **Settings → Overview → Review prompt changes…** when both libraries edited a prompt, the same UUID was already present on first link, or the home history changed after a backup restore. Compare the local and home copies, choose which to keep, and sync again. Editing either copy while the comparison is open requires a fresh review. If a complete home scan finds an acknowledged prompt missing, **Restore Chatbook copy on home** republishes it after confirmation.

When two different UUIDs need the same name, rename one in its library and retry. When a shared keyword has incompatible spelling, resolve its spelling in the owning library. Other records can still sync. An old tombstone without enough retained information to recover its original fields stays held.

## Verification

The paired tests run an authenticated home server with file-backed Prompt Libraries. They exercise both recipe formats, exact definition text, fresh offline reads, first link, concurrent edits, retry after a lost response, Trash and restore. Set `TLDW_SYNC_SERVER_ROOT` and `TLDW_SYNC_SERVER_PYTHON` to the matching server checkout and its Python, then run `python -m pytest Tests/Sync_Interop/test_prompt_artifacts_live.py`. [Paired tests](../../Tests/Sync_Interop/test_prompt_artifacts_live.py) · [Ownership and format decision](../../backlog/decisions/381-prompt-library-artifact-sync.md)
