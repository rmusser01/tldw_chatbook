# Conversation Outputs section: design

Status: Approved by the owner, 2026-12-25
Date: 2026-12-22
Task: TASK-38935 (read-only list). Actions on entries are TASK-42311.
Decision: [ADR-436](../../../backlog/decisions/436-console-conversation-outputs-read-projection.md)

## Intent

Give the user one reliable place, beside the chat, to see what this conversation
produced, which reply produced it, and whether it is still there.

**Anti-goals:** a second artifact store, a list that hides failures as "empty",
and a list that slows typing, streaming or chat switching.

## Decided by the owner

- Files the assistant changes in project folders appear as **one row per turn**.
- The list is a **section in the Console's right-hand panel**.

## Approaches considered

| Approach | Trade-off | Result |
| --- | --- | --- |
| Section in the right-hand panel | Always beside the chat; long titles are cut off | Chosen by the owner |
| Tab in the Conversation Inspector | More room; covers the chat, new outputs go unnoticed | Not chosen |
| Derive rows from on-screen messages only | Simplest; misses notes and Chatbook artifacts | Ruled out |

## What the user sees

```
Outputs                    5 ▾
 Canvas  Budget planner, rev 3
         saved · reply at 14:02
 Files   5 changed, tldw_chatbook
         on disk · reply at 13:58
 Image   Red dragon
         saved · reply at 13:40
 Video   Dragon in flight
         missing · reply at 13:31
 Note    Tax checklist
         saved · source reply unknown
```

- Below Agents and Tools, collapsed by default. The open state is remembered.
- Newest first. At most 50 rows are shown; the header has the full count, and a
  line says when older entries are not shown.
- Empty: "No outputs in this conversation yet."
- Rows cannot be clicked. The only control is **Refresh**, which rereads.

## What is listed

| Kind | Read from | Belongs to this conversation when | Status shown |
| --- | --- | --- | --- |
| Generated image | The message and its generation metadata | The message is on the active branch | saved; temporary in a temporary chat; missing if its data is gone |
| Generated video | Message video metadata and `VideoStore.resolve_state` | The message is on the active branch | temporary while the file exists; saved for a recovered copy; missing after it expires |
| Canvas | `ConsoleCanvasController.list_session_canvases` | The Canvas service says it is reachable from the active branch | saved, or temporary |
| Changed files | `change_snapshots` joined to its run | The run belongs to the conversation and its reply is on the active branch | on disk, undone, folder missing, folder no longer linked, or tracking failed |
| Note | Notes with the keyword `conversation:<id>` | The keyword matches exactly | saved |
| Chatbook artifact | `artifact_read_snapshot()` | `metadata.conversation_id` matches exactly | saved |

Rules:

- **Branches.** An item whose source reply is on another branch is not listed. An
  item whose reply cannot be found is listed as "source reply unknown".
- **Canvas.** One row per Canvas, showing the revision current on this branch
  and that revision's reply. Earlier revisions are not separate rows, because a
  Canvas can have 100.
- **Images.** One row per image reply. Several versions show as "3 versions".
  Images the user attached are not outputs.
- **Changed files.** One row per turn and folder, using the recorded counts. No
  diff is computed. When Change Review is off for the workspace, the section
  says "File changes aren't tracked here".
- **Deleted items** are not listed. Their owner no longer has a record of them.
- Saves to Media and Prompts are out of scope: the task names notes and artifacts.

## Recording the link on save

Today only "capture answer as note" records its conversation. It and the Chatbook
save record the in-memory message ID, which changes on every reload.

- Every Console note save that has a source conversation uses the existing
  `console_note_provenance_keywords` helper.
- Notes and Chatbook saves record the persisted message ID when there is one.
- Existing notes and artifacts are not rewritten. Unlinked notes stay unlisted;
  a stale message ID shows as "source reply unknown".
- The `notes.conversation_id` and `message_id` columns are not written. Sync owns
  them, and filling them would change what is sent to a server.

Cost: each conversation with a saved note adds a `conversation:<id>` keyword to
the keyword list, as "capture answer as note" already does.

## How it works

- `Chat/console_outputs.py`: entry types and pure functions that turn each
  owner's records into rows. No Textual, no writes, no storage.
- `UI/Console_Modules/outputs_section.py`: captures the session, conversation,
  branch and workspace on the UI thread, reads in a background worker, and shows
  the result only if all four still match.
- The view is the existing `ConsoleInspectorSection`, mounted lazily.
  `chat_screen.py` has 5 lines left under its size limit, so the wiring goes
  through the existing `inspector_data` hooks.
- Reads happen only while the panel and section are open: on opening, on a chat or
  branch switch, when a reply finishes, after a Console save, and on Refresh.
  Never per streamed chunk. While closed, the header shows no count.
- Each source is read on its own. One failure shows, for example, "Notes couldn't
  be read" and the rest still appear.
- Titles are shown as plain text, never as markup.

## Tests

- Real owners and databases for each kind: saved, temporary, missing and deleted.
- Reload: a newly saved note and artifact still find their reply; an old ID
  shows "source reply unknown".
- Branch switching, a revoked or missing folder, and each source failing alone.
- Mounted: mixed kinds, empty, tracking off, more than 50 rows, and switching
  chats while a slow read is running, with no rows left from the previous chat.
- A before-and-after check that reading changes no database or file.
- Existing start-up import, CSS and size limits still pass.
- A live run in a separate test profile.

## Left to the implementer

Exact wording that fits the panel width, row colours from the existing status
styles, and the split into commits.

Details the code check settled later (reply labels in temporary chats, partly undone
files, work by sub-agents after a turn) are in the
[plan](../plans/2026-12-25-conversation-outputs.md#settled-while-planning).
