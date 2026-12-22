# Temporary Conversations — Design

**Date:** 2026-07-31
**Status:** Approved (design); implementation not started

## Purpose

Let a user hold a Console conversation that is never written to local storage.
The chat lives only in memory: it disappears when its tab closes or the app
restarts, and it leaves no conversation row, no message rows, and no derived
files behind.

The promise the UI makes is **"not saved locally"** — nothing weaker, nothing
stronger. What a provider does with the prompt after it leaves the machine is
explicitly out of scope, and no copy may imply otherwise.

## Scope

In scope:

- No `conversations` or `messages` rows for the chat.
- No derived local artifacts from the chat: no generated image files, no
  chatbook exports, no RAG/embedding indexing of its content.

Out of scope (deliberate, user-confirmed):

- In-process traces. The running app may hold the chat in memory caches,
  rewind buffers, and the screen-state snapshot; only durability is promised.
- Provider-side retention. No warning or refusal based on the provider.

## Architecture

### The flag

`ConsoleChatSession` gains `ephemeral: bool = False`, set when the session is
created and changed only by the explicit promote action. It sits with the
other identity fields (`runtime_backend`, `assistant_kind`, `character_id`).

### The gate

`ConsoleChatStore.persist_session_if_needed` returns `None` immediately when
`session.ephemeral` is true, before the persistence adapter is consulted. Its
documented contract widens from "`None` when no persistence adapter is
configured" to "…or when the session is temporary", and the docstring is
updated to say so.

This single gate is the entire durability mechanism, and it works because that
function is how a session acquires its `persisted_conversation_id`. Message
flushes call it to obtain that id, then return early when it yields `None`
(`console_chat_store.py:2578`), and other durable writes are gated on the
session already owning a persisted conversation. With no id, those paths no-op
along a branch they already take today whenever no persistence adapter is
configured.

**Why not guard each write site.** 43 sites consult `self.persistence`.
Guarding all of them makes the guarantee depend on having found every one, and
a missed site writes silently. Gating the id means a missed site fails toward
*not writing*. The failure direction is the point.

**Second door.** `restore_persisted_session` assigns
`persisted_conversation_id` directly, bypassing the gate. It is unreachable
for ephemeral sessions, which are never restored from the database, but the
implementation adds a guard so a later change cannot quietly open it.

### Data flow

Messages append with `persist=False` and live in the store's in-memory list.
The transcript, rewind, variants, regeneration, and edit-resend all read from
memory and behave identically to a normal chat. Provider calls are unchanged:
context is assembled from in-memory messages, so the send path never needs to
know the chat is temporary.

### Death

Closing the tab drops the session and its messages. An app restart takes
everything, because the screen-state store is memory-only by design
(`UI/Navigation/screen_state_store.py`: "Memory-only ownership for cross-visit
screen snapshots"). No cleanup code is required, because nothing reached disk.

### Promotion

"Save this chat" runs in **one transaction**: clear `ephemeral` (which is what
opens the gate), mint the conversation via `persist_session_if_needed`, then
flush each message with `persist_message_if_needed`. That function is
idempotent and no-ops only without an adapter or on an already-persisted row,
so it flushes every unpersisted message — no deferral arming required.

On failure the transaction rolls back **and `ephemeral` is restored to true**,
so a failed save leaves a still-temporary chat rather than one that silently
starts persisting on the next send. A half-saved conversation is never left in
history.

## UX surface

### Entry

A new action, `action_new_temporary_console_tab`, creating a session exactly as
`action_new_console_tab` does but with `ephemeral=True`. Reachable by:

- the command palette entry "New temporary chat" (guaranteed path);
- a "New temporary chat" button in the tab strip beside the existing
  `#console-new-chat-tab` button, in `console_session_surface.py`;
- ~~`Alt+T`~~ — a chord binding was tried for consistency with the existing
  Alt family (`Alt+M` model, `Alt+W` workspace) and its mnemonic link to
  `Ctrl+T` (new tab), gated on live-terminal verification before being
  committed to. Verification failed (see "Live verification" →
  "`Alt+T` — FAILED (defect), removed") and the binding was removed; the
  palette and tab-strip paths are the only entry points.

The existing `Ctrl+T` / "New tab" path keeps its current meaning.

### Marking

- The tab title renders as `Temporary · <title>`. **Presentation only** —
  derived at render time from the flag, never written into `session.title`,
  so promotion cannot save a conversation literally titled "Temporary · …"
  and renaming does not fight the marker.
- The shell chip strip shows a `Temporary — not saved` chip beside
  Provider/Model/Character, present only in temporary chats (following the
  retrieval-scope chip, which hides entirely when it has nothing to say).

### Promotion controls

Two entry points into one handler:

- the composer menu gains "Save this chat", shown only in temporary chats;
- the `Temporary` chip is an action chip — click or Enter/Space offers the
  same save, reusing the `ConsoleModelChip`/`ConsoleAssistantChip` pattern.

After promotion the marker and chip disappear and a toast confirms the chat is
saved.

### Blocked actions

Disabled with a stated reason, never hidden, matching the convention used for
Generate Caption. This section named two actions (Generate Image, Save
Chatbook) before implementation began; the task 1 sink audit found six more
reachable from a Console chat. The complete, current list — all eight, with
what each writes and why — is the `## Sink audit (task 1)` table further
down in this document, backed by
`tldw_chatbook.Chat.console_ephemeral.EPHEMERAL_BLOCKED_ACTIONS`. Treat that
table as authoritative; do not re-derive the blocked-action list from this
paragraph alone.

RAG indexing of the chat's own content is skipped silently: it has no user
control to disable, so there is nothing to label. RAG **retrieval** stays
fully available, because reading the index stores nothing.

Attachments stay allowed. Staging holds bytes in memory and references the
file the user already has; `attachment_core` performs no copy, so no new
artifact appears.

## Risks and mitigations

**The flag must round-trip through `save_state`/`restore_state`.**
`save_state` serializes sessions as an explicit field list. If `ephemeral` is
omitted, navigating Console → another screen → Console restores the session
without it, silently converting a temporary chat into a persisting one, and
the next send writes it to the database. The field is added to both the
serializer and the restore path, pinned by a round-trip test. This is the
highest-severity risk in the design: the path that makes a temporary chat
survive screen navigation is the same path that would drop its guarantee.

**Sink enumeration, not the gate, is the residual risk.** The gate covers the
store rigorously. "No derived local artifacts" rests on the blocked-action
list being complete. Implementation begins with an explicit audit: does
attaching ingest into the Media DB? do other export or generation paths write
files? Findings extend the table above rather than being assumed absent.

## Testing

**The proof test.** Run a complete temporary conversation against a real
in-memory SQLite database — send, receive, regenerate, rewind, edit-resend —
then assert the `conversations` and `messages` row counts are unchanged from
before the chat began.

**This test is vacuous without its control.** A harness with
`persistence=None` passes it trivially. The same test must show a *normal*
chat in the *same* harness writing rows. Without that control the test proves
nothing, and flag-assertions ("`ephemeral` is True") would pass even against a
completely broken gate.

Supporting tests:

- `ephemeral` survives a `save_state`/`restore_state` round trip.
- Promotion writes exactly the on-screen messages, in order, and is
  idempotent when triggered twice.
- Promotion failure rolls back: no partial conversation, chat stays temporary.
- Blocked actions report disabled-with-reason in a temporary chat and stay
  enabled in a normal one.
- RAG retrieval works in a temporary chat while indexing is skipped.
- Closing the tab leaves no rows.
- The tab marker is not present in `session.title`.

## Edge cases

- **Screen navigation is not "reload."** Leaving Console and returning keeps
  the chat alive — intended, and the reason the round-trip test above exists.
- **Promotion mid-stream** is allowed; an in-flight reply persists on
  completion through the normal path, the gate being open by then.
- **Failed and send-blocked messages** already append with `persist=False` and
  need no special handling.
- **The conversation switcher** will not list temporary chats among persisted
  conversations (no row exists); the in-memory tab switcher will, correctly,
  because the tab is open.
- **Auto-title updates** call through persistence and no-op without a
  conversation id.

## Decided: no save prompt on close or quit

Closing a tab discards silently, and so does quitting the app with temporary
chats open. The marker and the chip are the protection against doing it by
reflex; a confirmation dialog would contradict the feature's whole premise,
nag on every quit, and train the user to dismiss it. Adding a prompt later is
a small change if real use shows people losing work they wanted.

## Sink audit (task 1)

Ran the four searches below and read every hit, then traced the Console
message-action row and composer menu in `chat_screen.py` by hand (the two
known sinks — Generate Image and Save Chatbook — live there, and reading the
surrounding dispatch table surfaced siblings the greps alone did not).

```
grep -rn "generate-image\|save-chatbook\|save_chatbook" tldw_chatbook/UI/Screens/chat_screen.py
grep -rn "def .*write\|open(.*[\"']w\|\.write_bytes\|\.write_text\|save_image\|export" tldw_chatbook/Chat/ tldw_chatbook/Widgets/Console/
grep -rn "index_conversation\|index_message\|embed\|add_to_index" tldw_chatbook/RAG_Search/ | grep -i "conversation\|chat"
grep -rn "media_db\|Client_Media_DB" tldw_chatbook/Chat/attachment_core.py tldw_chatbook/UI/Screens/chat_screen.py
```

The second and fourth searches are scoped to `tldw_chatbook/Chat/` and
`tldw_chatbook/Widgets/Console/`, which does not include
`tldw_chatbook/UI/Screens/chat_screen.py` itself — that is where the actual
`write_bytes`/DB-insert calls for the message-action row live, so they do
not appear as direct grep hits. They were found by reading the dispatch
table the first search's `save-chatbook` hit sits in
(`chat_screen.py:1664`, `WorkbenchActionRequested` handling) and following
its sibling action ids in the selected-message action row
(`console_message_actions.py`, `_parse_console_message_action_button_id`).
That row turned out to hide five more local-write sinks the design's known
list did not name — this is exactly the residual risk the design called
out ("Sink enumeration, not the gate, is the residual risk").

**Follow-up (review pass):** the message-action row's `speak` entry
(`console_message_actions.py:74,77`) dispatches to
`TTSMessageSpeechRequestEvent` (`chat_screen.py:16403-16419`), which drives
`_append_tts_artifact_chunk` in
`tldw_chatbook/Event_Handlers/TTS_Events/tts_events.py:1160-1165` —
`audio_file.write(chunk)` on a real file. That call sits outside all four
greps above (it's in `Event_Handlers/`, not `Chat/` or `Widgets/Console/`)
and was missed in the first pass. Verified directly: the artifact is created
by `get_temp_manager().create_temp_file(...)`
(`tts_events.py:1151-1159`, `Utils/secure_temp_files.py`, which wraps stdlib
`tempfile` — OS temp space, not a user-facing save location), is never
exposed to the user as a path, and is removed by
`secure_delete_file` either immediately on stop/cancel/error
(`_discard_tts_artifact`) or after a 5-second drain on natural playback
completion (`_cleanup_audio_file`, `tts_events.py:1363,1404`), and again on
app shutdown (`cleanup_tts_resources`). It is a streaming playback buffer,
not a durable artifact the user can find afterward — a different kind of
write than the eight blocked actions above, which all persist until the
user deletes them. Agreeing with that read: **no block needed**; blocking
`speak` would break TTS in a temporary chat for no local-durability benefit.
Added as a table row rather than a registry entry, matching the RAG-sidecar
row's precedent of documenting a reachable-but-not-applicable hit.

| Sink | Reachable from a temporary chat? | Writes what | Decision |
| --- | --- | --- | --- |
| Generate Image (`generate-image`, composer menu → `/generate-image`) | Yes — composes from the in-memory draft/session | PNG file to the configured image save location | blocked |
| Save Chatbook (`save-chatbook`, Workbench button, `chat_screen.py:1664`, `handle_console_save_chatbook:16230`) | Yes — Workbench action, no persisted conversation required to invoke | Chatbook export file | blocked |
| Save Image (`save-image`, message-action row, `_save_console_message_image`, `chat_screen.py:16669-16800`) | Yes — reads the message's in-memory attachment bytes first, only falls back to a DB fetch when `persisted_message_id` is set (never true for a temporary chat) | Image bytes (`target.write_bytes`) to the configured save location | blocked (new) |
| Save as Note (`save-as-note`, `_save_console_message_as_note`, `chat_screen.py:16807-16857`) | Yes — reads the message from the in-memory store only | Row in the local Notes database via `notes_scope_service.save_note` | blocked (new) |
| Save as Media (`save-as-media`, `_save_console_message_as_media`, `chat_screen.py:16859-16912`) | Yes — same, in-memory message content only | Row in the local Media DB via `media_db.add_media_with_keywords` | blocked (new) |
| Save as Prompt (`save-as-prompt`, `_save_console_message_as_prompt`, `chat_screen.py:16913-16986`) | Yes — same | Row in the local Prompts DB via `prompts_db.add_prompt` | blocked (new) |
| Save as Chatbook, per-message (`save-as-chatbook`, `_save_console_message_as_chatbook`, `chat_screen.py:16987-17073`) | Yes — same; distinct from the Workbench-level Save Chatbook button | Chatbook artifact file via `local_chatbook_service.create_chatbook` | blocked (new) |
| Save context snapshot (`save-context`, `#console-context-save` in `ConsoleContextModal`, `console_context_modal.py:287-302`, opened by `action_view_chat_context`, Ctrl+Shift+P) | Yes — dumps the live transcript and next-send payload of the active session, temporary or not | JSON file to `~/Downloads/chatbook_context_*.json` | blocked (new) |
| Text-to-speech playback (`speak`, `_append_tts_artifact_chunk`, `tts_events.py:1151-1165`, dispatched from `chat_screen.py:16403-16419`) | Yes — any completed assistant message in any Console chat, temporary or not | Decoded audio bytes to an OS-temp playback file (`get_temp_manager()`), secure-deleted within seconds of stop/completion/shutdown, never exposed to the user as a path | allowed (transient playback buffer — not blocked; found in review, not the original four searches) |
| RAG indexing of the chat's own content (`conversation_index_entry`/`conversation_document`, `ingestion_indexing.py:586-631`) | No — requires `conversation.get("id")`; a temporary chat has no `conversations` row for the indexer to read | Nothing, for a temporary chat | no-op (needs a conversation id) |
| Legacy RAG-context/citation sidecar (`ChatConversationService.record_message_rag_context` / `_save_rag_context_store`, `chat_conversation_service.py:322-330,745-788`) | No — requires an already-persisted message row (`db.get_message_by_id`), and is not wired into `console_chat_controller.py` or `console_chat_store.py` at all (zero references) | JSON sidecar file, but only for non-Console flows | no-op (not reachable from Console) |
| Generate Caption (`generate-caption`, composer menu, `_insert_console_caption_prompt`) | Yes | Nothing — appends a pre-canned prompt string to the in-memory draft | allowed (no write) |
| Narrate Entire Conversation (`narrate-conversation`, composer menu) | Yes | Nothing — feature is unimplemented; the handler only shows an information toast | allowed (no write) |
| Impersonate (`impersonate`, composer menu, `_run_console_impersonate`) | Yes | Nothing — drafts the user's next message via a model call and inserts it into the composer | allowed (no write) |
| Attachment staging (`attachment_core.py`: `process_attachment_path`, `process_attachment_bytes`, `load_processed_file`) | Yes | Nothing — zero `write`/`save` call sites in the file; bytes are staged in memory and referenced from the original path | allowed (no write) |
| Agent **tool** calls in an ordinary reply (`create_note`/`update_note`/`write_file`, `Agents/tool_catalog.py:399-422` gateable built-ins, composed for every reply by `console_agent_bridge.py`'s `_compose_run_registry_and_allowed`, dispatched from `BuiltinToolProvider.invoke`) | Yes — a temporary chat runs the same agent loop as any other; the running session's identity was never threaded into tool dispatch at all before final-review F4 | Notes-DB row (`create_note`/`update_note`) or a file on disk (`write_file`) | blocked (final-review F4, new) |
| MCP tool calls and skill-provided tool calls in an ordinary reply (`Agents/mcp_tool_provider.py`'s `MCPToolProvider`, `Agents/tool_catalog.py`'s `SkillToolProvider`, both composed into the same run's catalog alongside `BuiltinToolProvider`) | Yes — same agent loop, same temporary chat | Whatever the connected MCP server or invoked skill writes — server-defined, unaudited here; could include local files or DB rows | blocked outright (choke-point fix, new — see below) |

Six new rows extend `EPHEMERAL_BLOCKED_ACTIONS`: `save-image`,
`save-as-note`, `save-as-media`, `save-as-prompt`, `save-as-chatbook`, and
`save-context`. The blocked-action table in the UX-surface section above
predates this audit and only lists the original two; the full, current list
is `tldw_chatbook.Chat.console_ephemeral.EPHEMERAL_BLOCKED_ACTIONS`, and
task 9's UI wiring is scoped to all eight entries, not just the original
two.

**Follow-up (TASK-48345, 2026-12-22): prompt history, a sink added after this
audit.** TASK-1364 (2026-08-05) began appending every accepted prompt to
`prompt_history.jsonl`, for Up-arrow recall and ghost text. That file is not
keyed by a conversation id, so the `persisted_conversation_id` guard never saw
it, and prompts from a temporary chat were written to disk in full. A temporary
chat now keeps its own history in memory, on its session
(`Chat/prompt_history.py`'s `chat_prompt_history`), dropped when the chat
closes. After **Save**, later prompts go to the shared file; earlier ones stay
in memory. Entries written before the fix carry no chat id, so they cannot be
told apart and are not removed.

**Follow-up (final-review F4): a 9th sink the task-1 audit above could not
see.** The four greps and the by-hand trace both scoped to `Chat/`,
`Widgets/Console/`, and `chat_screen.py`'s `action_id` dispatch table —
none of which cover agent **tool** dispatch, a separate mechanism from the
UI action_id table. A run's tool catalog is actually composed from
*several* `ToolProvider` implementations side by side
(`Agents/tool_catalog.py`'s `ToolProvider` protocol) —
`BuiltinToolProvider`, `Agents/mcp_tool_provider.py`'s `MCPToolProvider`,
and `Agents/tool_catalog.py`'s `SkillToolProvider` — composed and invoked
from `console_agent_bridge.py`. The F4 fix described here reached only the
first of the three; all three are covered by the choke-point fix in the
following section. `Agents/
tool_catalog.py:399-422` registers `create_note`, `update_note`, and
`write_file` as built-ins the Console agent bridge composes for **every
ordinary reply** (`console_agent_bridge.py:1030`,
`_compose_run_registry_and_allowed`), not just explicit tool-invocation
UI. Nothing gated these on a temporary session before this fix: a model
could call `write_file` or `create_note` mid-reply in a temporary chat
exactly as it could in a saved one.

Mitigating, and why this was lower urgency than the eight UI-action sinks
above: each of the three tools is **off by default**
(`get_cli_setting("tools", entry.gate_key, False)` — the tool is not even
registered into the run's catalog unless the operator has explicitly
turned it on in Settings) and, when on, still requires **per-turn
approval** through the built-in tool-review hook
(`console_chat_controller.build_tool_review_hook`) before `invoke()` ever
runs it — a temporary chat could only reach one of these writes with a
double opt-in (gate enabled AND a call approved that turn), never as a
byproduct of ordinary chatting.

Fixed by threading the running session's `ephemeral` flag from
`ConsoleChatStore.session_is_ephemeral` (new accessor, mirrors
`session_workspace_id`) through `ConsoleAgentBridge.run_reply` →
`_compose_run_registry_and_allowed(ephemeral=...)` →
`BuiltinToolProvider(ephemeral=...)`, which `invoke()` now checks FIRST —
before the approval gate, since this is an absolute local-durability
boundary rather than a permission decision, and must win even over an
already-approved call. The refusal reason comes from the same
`EPHEMERAL_BLOCKED_ACTIONS` registry as the eight UI actions above (now
also keyed by the three tool names, not just UI `action_id`s), so the
model-facing error text follows the same "names the artifact, never
overstates the guarantee" convention. `read_file`/`list_directory`/
`glob_files`/`grep_files` and the always-on `calculator`/
`get_current_datetime` are untouched — read-only tools produce no local
artifact and keep working in a temporary chat.

`EPHEMERAL_BLOCKED_ACTIONS` is therefore not "the" registry for every
artifact-producing sink — it is the registry for two specific shapes: the
static `action_id`-dispatched UI actions (composer menu, workbench,
message-action row), and these three write-shaped agent built-ins. It is
consulted for **audited** tools only; see the next section for everything
else.

### Tool dispatch is gated at the choke point, not per provider

Threading `ephemeral` into `BuiltinToolProvider` fixed one provider. A
run's catalog holds three (`BuiltinToolProvider`, `SkillToolProvider`,
`MCPToolProvider`), all behind one `ToolProvider` protocol, and gating
only the first repeats the exact mistake this feature's architecture
exists to avoid: everywhere else the design gates at a single point so a
missed path fails toward *not writing*. Fixed by moving the boundary to
the shared choke point every provider's `invoke()` is reached through.

**What is enforced, and where:**

| Where | What it does |
| --- | --- |
| `Chat/console_ephemeral.py`'s `tool_blocked_reason(name, source=…, ephemeral=…)` | Owns the policy in one function. A tool whose catalog `source` is in `EPHEMERAL_AUDITED_TOOL_SOURCES` (today: `{"builtin"}` — this repo's own code, so "does it write locally?" is answerable by reading it) is judged per name against `EPHEMERAL_BLOCKED_ACTIONS`. **Every other source refuses**, including `None` (caller could not resolve one). |
| `Agents/tool_catalog.py`'s `ToolCatalogRegistry.__init__(ephemeral=…)` / `invoke_by_name` | **The guarantee.** `invoke_by_name` is the single line every provider's `invoke()` is dispatched from; it resolves the tool's `source` (cached in the same `list_catalog()` sweep as the owner and name maps) and returns `ToolResult(ok=False, error=…)` before dispatch when the policy refuses. Never raises — the pure loop must not see exceptions out of tool invocation. |
| `Agents/tool_catalog.py`'s `BuiltinToolProvider.invoke` | Unchanged from the F4 fix; now defense in depth behind the choke point. |
| `Chat/console_agent_bridge.py`'s `_compose_run_registry_and_allowed` | Defense in depth (UX, not the guarantee): a temporary run registers neither `SkillToolProvider` nor the MCP provider, and its allow-list is builtins + `spawn_subagent` only — so the model is never offered a tool whose only possible outcome is a refusal. The `invoke_by_name` guard holds independently of this filtering, and `Tests/Chat/test_console_agent_bridge.py::test_invoke_by_name_refuses_an_mcp_tool_only_in_a_temporary_run` proves it by registering a provider straight onto a hand-built registry with no allow-list in the picture at all. |

**Why skills and MCP refuse *wholesale* rather than per name.** Both are
arbitrary third-party code. An MCP server tool can do anything its server
implements; a skill's own sub-agent run can call whatever its rendered
prompt directs. There is no static property of the name or schema that
establishes a tool does not write locally, and a guarantee that reads "not
saved locally" cannot rest on hoping it doesn't. Unknown capability fails
toward not-writing, exactly as the store's persistence gate does. Read-only
built-ins (`read_file`, `list_directory`, `glob_files`, `grep_files`,
`calculator`, `get_current_datetime`) are unaffected and keep working.

**Why the default is refuse rather than a list of known-bad sources.** The
whitelist means a fourth provider added later is covered on the day it is
added, without anyone remembering to come back to this file. That is the
one property a blacklist could not have given.

The refusal sentence (`EPHEMERAL_UNAUDITED_TOOL_REASON`) follows the same
convention as every other row: it names what would happen ("may write to
this device" — genuinely all that is knowable) and never implies privacy.

Tests live in `Tests/Chat/test_console_ephemeral.py` (the policy function,
including the unknown-source and outside-a-temporary-chat controls) and
`Tests/Chat/test_console_agent_bridge.py` (the choke point and the
composition). Every refusal assertion carries its allowed-normally control
in the *same* test, because the dangerous failure direction here is a
guard that fires unconditionally: that would break MCP and skill tools for
every user of the app while leaving every "assert refused" test green.
Verified by mutation — forcing the guard on fails the control halves (9
tests, including the pre-existing end-to-end `test_run_reply_refuses_
write_file_in_an_ephemeral_session_end_to_end`), forcing it off fails
exactly the four choke-point refusal halves.

**Residual, deliberately out of scope:** the skill *spawn* path
(`agent_service`'s `invoke_tool` → `_BridgeSkillRunner.run` → `spawn`)
never reaches `invoke_by_name` at all, so in a temporary session a skill
call is stopped by the allow-list instead — `allowed_tools` no longer
carries skill names, so the loop returns `Tool not permitted: <name>`
before any skill renders. The call is refused either way; only the wording
differs from the ephemeral-specific sentence.

## Live verification

Run in a real terminal (tmux, 235x52) on 2026-08-01 against HEAD `3b4166eb1`,
under an isolated profile (`TLDW_CONFIG_PATH` → a scratch config, data in
`~/.local/share/tldw_cli/verify_ephemeral`, deleted afterwards). Nothing below
is inferred from a test; every persistence claim is a direct SQLite query
against the profile the running app was writing to.

Two harness defects had to be fixed before anything could be measured. The
row-count script in the task brief globs `*.sqlite*`, but the database is
`tldw_chatbook_ChaChaNotes.db` — it matched nothing and printed no output,
which reads exactly like "zero rows, feature works". And a bare scratch profile
locks the composer (`Composer unlocks after setup`), so the send path cannot be
exercised at all until `[first_run] setup_completed` and a provider are
configured. A stub `openai` key was used; its `401` reply is itself evidence
that sends genuinely left the app.

### Alt+T — FAILED (defect), removed

`Alt+T` creates the tab when focus is **outside** the composer (`◌ Chat 2`
appeared after `F6`). With focus **in the composer** — the normal state while
chatting — it creates nothing and inserts a literal `t` into the draft; the tab
strip was byte-identical before and after. `Alt+M` fails the same way, so this
is neither a tmux artifact nor specific to this feature: in Textual 8.2.7
`Key("alt+t", "t").is_printable` is `True`, so the focused `Input` eats the key
and the screen binding never runs. Every `alt+<letter>` binding on this screen
is affected. The binding is therefore not dead code, but it is unreachable
where users would press it, and it corrupts the draft when they do.

**Decided: removed.** Advertising a shortcut that types a stray character into
the user's draft is worse than advertising none. The `Binding("alt+t", ...)`
entry was deleted from `ChatScreen.BINDINGS`; `action_new_temporary_console_tab`
itself, the command-palette entry, and the tab-strip button are unaffected —
they were always the guaranteed paths (see "Both guaranteed routes work"
below). The app-wide `alt+<letter>`-vs-printable-key defect that caused this
is out of scope for this feature and was not otherwise investigated or fixed.

Both guaranteed routes work: the palette (`Console: New temporary chat` →
`◌ Chat 3`) and the tab-strip `Temporary` button (→ `◌ Chat 4`). Neither wrote a
row.

### Zero local writes — VERIFIED, against a writing control

| step | conversations | messages |
| --- | --- | --- |
| baseline | 0 | 0 |
| **control**: message sent in a normal tab | **1** | **1** |
| message sent in the `◌` tab | **1** | **1** (unchanged) |

The control establishes that the harness, the database and the write path all
work. The temporary message rendered in the transcript and reached the provider,
then added nothing. Two temporary tabs were still open at `Ctrl+Q`; the counts
were unchanged after quit, so shutdown does not flush them either.

### Promotion — VERIFIED end to end

Clicking the `Temporary — not saved` chip took the database from
`conversations=1 messages=1` to `conversations=2 messages=3`. The new
conversation is titled `hello from a temporary chat` and carries both its user
message and its system message — the whole tree, per `2b4f56541`. The `◌`
marker and the chip both disappeared. The `Assistant [failed]` placeholder did
not persist, which is consistent with `_persist_new_message_or_defer` deferring
empty messages.

### Blocked actions — VERIFIED, with a control

Composer `☰` menu, read from an ANSI-colour capture because disabled state is a
colour rather than text:

| | temporary chat | normal chat (control) |
| --- | --- | --- |
| `Save this chat` | present, enabled | **absent** |
| `Generate Image` | **disabled**, fg `31,31,31` on bg `3,3,3` | **enabled**, fg `233,236,238` on bg `88,109,130` |

Hovering the disabled entry rendered its reason: *"Generating an image writes a
file to disk — not available in a temporary chat."* The chip likewise appears on
the `◌` tab and is absent on the normal tab.

Two caveats recorded honestly. First, the disabled label renders at roughly
1.1:1 contrast — legible as "inactive", but not actually readable without
hovering; worth a follow-up. Second, the workbench `Save Chatbook` button is
dimmed in a temporary chat, but the control showed it dimmed in a **normal**
chat too, with identical colours — its disabled state has another cause in this
profile and is **not** evidence for this feature. The composer menu is the only
surface where the temporary/normal difference was demonstrated live.

The other six blocked sinks (`save-image`, `save-as-note`, `save-as-media`,
`save-as-prompt`, `save-as-chatbook`, `save-context`) were not exercised live —
they hang off a per-message action row that needs an assistant reply, and no
provider was available. They remain covered by unit tests only.

### What stays available — switcher VERIFIED, RAG NOT COMPLETED

The session switcher listed three entries, carrying its own control:

```
control message in a normal...   Chats - active session
control message in a normal...   Chats - saved chat     <- persisted row, normal chat only
hello from a temporary chat      Chats - open session   <- open tab, no saved-chat row
```

The normal chat has a `saved chat` row; the temporary chat has none and appears
only as an `open session`. Clicking it switched to the tab with the `◌` marker
and chip restored, confirming it stays switchable and that the ephemeral flag
round-trips through screen state.

`Run Library RAG` is enabled (not blocked) in a temporary chat. A retrieval was
**not executed**: the scratch profile has an empty library, so a run would
return nothing either way. Confirming that retrieval returns results in a
temporary chat still needs a profile with an indexed corpus.
