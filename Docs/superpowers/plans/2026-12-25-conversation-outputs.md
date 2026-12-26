# Conversation Outputs Section Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A read-only "Outputs" section in the Console's right-hand panel that lists what the current conversation produced, which reply produced it, and whether it is still there.

**Architecture:** Pure functions turn each owner's records into rows. One reader calls the six owners in a background worker, each failing on its own. The panel shows the result in the existing `ConsoleInspectorSection`, only if the chat, branch and workspace have not changed since the read began.

**Tech Stack:** Python ≥3.12, Textual 8.x, SQLite, pytest.

**Spec:** [2026-12-22-conversation-outputs-design.md](../specs/2026-12-22-conversation-outputs-design.md)
**Task:** TASK-38935. **ADR required:** yes, [ADR-436](../../../backlog/decisions/436-console-conversation-outputs-read-projection.md), accepted 2026-12-25.

## Global Constraints

- No new table, migration, stored copy or retention promise. Reading changes no database or file.
- Rows are not clickable. The only control is **Refresh**.
- At most 50 rows, newest first. The header shows the full count.
- Fixed copy: `Outputs`, `No outputs in this conversation yet.`, `source reply unknown`, `File changes aren't tracked here`, and `<Source> couldn't be read` with sources `Images`, `Videos`, `Canvases`, `File changes`, `Notes`, `Chatbook artifacts`.
- Never write `notes.conversation_id` or `notes.message_id`.
- Titles are plain text, never markup.
- Reads happen only while the panel and the section are both open, and never per streamed chunk.
- Size limits, measured on dev `4588596edd`: `chat_screen.py` (24,670), `wiring.py` (4,062) and `AgentRuns_DB.py` (4,006) have **no** spare lines; `ChaChaNotes_DB.py` has 9. Never raise a limit.
- Never run `ruff format` on `chat_screen.py`, `review_selection.py` or `console_display_state.py`.
- Run every pytest with `HOME`, `XDG_*`, `TLDW_CONFIG_PATH`, `TMPDIR` and `--basetemp` in a scratch folder and `PYTHONPATH` set to this worktree. `RUN` below means that wrapper. Mounted tests need `pytestmark = pytest.mark.bootstrap_profile`.
- Commits end with `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>`.

## Settled while planning

Facts found in the code that the design did not cover:

1. **Reply times.** Console messages hold no time in memory. Saved chats read it from `messages.timestamp`. Temporary chats have none, so their rows say `reply 3` (third assistant reply on this branch) instead of `reply at 14:02`.
2. **Video status.** `VideoStore.resolve_state` returns `ready` for both temporary and recovered files. A path under `store.root` is `temporary`; any other ready path is `saved`; every other status is `missing`.
3. **Two change windows.** One turn can have a second record for work its sub-agents did after it ended. Both share one row, worded `5 changed, then 2 by sub-agents`. Counts are not added, because the same file may be in both.
4. **Partly undone.** Some of a turn's files can be undone. That shows `2 of 5 undone`; all of them shows `undone`.
5. **Selected-text and Side Chat saves** know their source chat but do not pass it on. Task 1 does.

## Review Focus

1. The user switches chats while "Summarize to note" waits for the model → the note is linked to the chat that was summarized. *(Task 1)*
2. The section is opened while a reply is still streaming → Canvases from finished replies are listed, not "Canvases couldn't be read". *(Task 3)*
3. A conversation has more than 50 linked notes → the header count is right and the older-entries line appears. `get_notes_for_keyword` stops at 50, so it is not used. *(Task 3)*
4. A title contains `[/]`, line breaks or is very long → it paints literally on one line and nothing crashes. *(Task 2)*
5. A read is slow and the user clicks Refresh or switches chats twice → only the last read is shown. *(Task 4)*

## File Structure

| File | Responsibility |
| --- | --- |
| `tldw_chatbook/Chat/console_outputs.py` (new) | Entry types; pure functions from records to entries and from entries to section state |
| `tldw_chatbook/DB/conversation_output_queries.py` (new) | Two parameterized reads: reply times, linked notes |
| `tldw_chatbook/Chat/console_outputs_reader.py` (new) | Calls each owner; isolates failures |
| `tldw_chatbook/UI/Console_Modules/outputs_section.py` (new) | Capture on the UI thread, worker, still-current check, visibility |
| `UI/Console_Modules/message.py`, `review_selection.py`, `wiring.py` | Link on save |
| `UI/Console_Modules/right_rail.py`, `inspector_data.py`, `Chat/console_rail_state.py` | Mount, hooks, remembered open state |

---

### Task 1: Record the conversation and saved reply on every Console save

**Files:**
- Modify: `tldw_chatbook/UI/Console_Modules/message.py` (`save_console_selection_note`, `_capture_console_answer_as_note`, `_save_console_message_as_note`, `_save_console_note_draft`, `_summarize_console_span_as_note`, `_save_console_transcript_as_note`, `_save_console_message_as_chatbook`)
- Modify: `tldw_chatbook/UI/Console_Modules/review_selection.py` (`_create_console_selection_note`), `wiring.py:3389`
- Test: `Tests/UI/test_console_output_links.py` (new); update the two-argument stubs in `Tests/UI/test_console_selection_notes.py` and `test_console_side_chat_retention.py`

**Interfaces:**
- Consumes: `console_note_provenance_keywords(*, conversation_id, message_id) -> list[str]`
- Produces: `save_console_selection_note(self, title: str, content: str, conversation_id: str | None = None) -> str | None`; the `save_selection_note` callback becomes `Callable[[str, str, str | None], Awaitable[str | None]]`; `_save_console_note_draft(self, draft, *, action_id: str, saved_copy: str, keywords: list[str])`

- [ ] **Step 1: Write the failing tests** against a real `CharactersRAGDB` and `NotesScopeService`, reading keywords back with `get_keywords_for_note`:

```python
EXPECTED = {"console", f"conversation:{conversation_id}", f"message:{persisted_id}"}

async def test_each_message_note_save_records_conversation_and_saved_message(save_name):
    # parametrized: capture-note, save-as-note, summarize-note, save-transcript-note
    assert set(keywords_of(note_id)) == EXPECTED
    assert note_row["conversation_id"] is None and note_row["message_id"] is None

async def test_selected_text_and_side_answer_notes_record_their_source_conversation():
    # save from session A while session B is active
    assert set(keywords_of(note_id)) == {"console", f"conversation:{conversation_a}"}

async def test_summary_note_keeps_its_chat_when_the_user_switches_during_the_model_call():
    assert f"conversation:{conversation_a}" in keywords_of(note_id)
    assert f"conversation:{conversation_b}" not in keywords_of(note_id)

async def test_unsaved_message_id_is_omitted_rather_than_recorded():
    assert not any(k.startswith("message:") for k in keywords_of(note_id))

async def test_chatbook_save_records_the_saved_message_id():
    assert record["metadata"]["message_id"] == persisted_id
```

- [ ] **Step 2:** `RUN Tests/UI/test_console_output_links.py` → FAIL on missing `conversation:` keywords.
- [ ] **Step 3: Implement.** Pass `message.persisted_message_id`, never `message.id`. Capture conversation and message IDs **before** the first `await` in each save. In `review_selection.py`, resolve the conversation from the session `source_session_id` names, before the save task is created. In `wiring.py`, replace the two-line lambda with one line that forwards all three arguments.
- [ ] **Step 4:** `RUN Tests/UI/test_console_output_links.py Tests/UI/test_console_selection_notes.py Tests/UI/test_console_side_chat_retention.py Tests/Chat/test_console_note_span_actions.py Tests/Chat/test_console_save_targets.py Tests/Architecture/test_module_size_ratchet.py Tests/Architecture/test_console_review_selection_controller_boundary.py` → PASS. An older test that expects the in-memory ID in `message:` changes to the saved ID.
- [ ] **Step 5:** Commit `feat(console): link saved notes and artifacts to their conversation (TASK-38935)`.

### Task 2: Entry types and row wording

**Files:**
- Create: `tldw_chatbook/Chat/console_outputs.py`
- Test: `Tests/Chat/test_console_outputs.py` (new)

**Interfaces:**
- Consumes: `InspectorSectionRow`, `ConsoleInspectorSectionState` from `Chat/console_inspector_state.py`; `CanvasListItem`
- Produces:

```python
OUTPUTS_SECTION_ID = "outputs"
MAX_OUTPUT_ROWS = 50

@dataclass(frozen=True, slots=True)
class ReplyRef:
    on_branch: bool
    created_at: datetime | None   # UTC; None in a temporary chat
    ordinal: int | None           # 1-based assistant reply on the active branch

Replies = Mapping[str, ReplyRef]  # keyed by the saved message ID, or the native one if unsaved

@dataclass(frozen=True, slots=True)
class MediaFact:                  # taken on the UI thread; never holds image bytes
    reply_id: str
    prompt: str
    versions: int = 1
    versions_with_data: int = 1
    video_name: str = ""
    video_extension: str = ""

@dataclass(frozen=True, slots=True)
class OutputEntry:
    key: str                      # stable, e.g. "canvas:<id>", "files:<run_id>:<root>"
    kind: str                     # Image, Video, Canvas, Files, Note, Chatbook
    title: str
    status: str
    tone: str                     # "", "blocked" or "error": existing row status classes
    reply: ReplyRef | None
    created_at: datetime | None   # the item's own time, used only when reply is None

@dataclass(frozen=True, slots=True)
class OutputsSnapshot:
    entries: tuple[OutputEntry, ...]
    failed: tuple[str, ...] = ()
    tracking_off: bool = False

def image_entries(facts: Iterable[MediaFact], replies: Replies, *, temporary: bool) -> list[OutputEntry]
def video_entries(facts: Iterable[MediaFact], replies: Replies, statuses: Mapping[str, str]) -> list[OutputEntry]
def canvas_entries(items: Iterable[CanvasListItem], replies: Replies, *, temporary: bool) -> list[OutputEntry]
def file_entries(rows: Iterable[Mapping[str, Any]], replies: Replies, folder_state: Callable[[str], str]) -> list[OutputEntry]
def note_entries(rows: Iterable[Mapping[str, Any]], replies: Replies) -> list[OutputEntry]
def chatbook_entries(records: Iterable[Mapping[str, Any]], replies: Replies) -> list[OutputEntry]
def outputs_section_state(snapshot: OutputsSnapshot | None, *, now: datetime) -> ConsoleInspectorSectionState
```

`folder_state(root)` returns `linked`, `missing` or `unlinked`. `snapshot=None` means a read is running for a chat with nothing to show yet: no rows, no summary, notice `Reading outputs…`.

- [ ] **Step 1: Write the failing tests:**

```python
def test_reply_on_another_branch_is_dropped_and_unknown_reply_is_kept(): ...
    # for every kind: on_branch=False -> not listed; ID absent -> listed, reply is None

def test_image_wording():
    # one version "Red dragon"; three "Red dragon, 3 versions"
    # saved / temporary / no data -> "missing"; 1 of 3 without data -> "1 of 3 versions missing"

def test_canvas_wording():      # "Budget planner, rev 3", "saved" or "temporary"

@pytest.mark.parametrize("row,folder,status,tone", [
    ({"tracking_error": "x"}, "linked", "tracking failed", "error"),
    ({"files_changed": 5}, "unlinked", "folder no longer linked", "blocked"),
    ({"files_changed": 5}, "missing", "folder missing", "blocked"),
    ({"files_changed": 2, "reverted": '["a","b"]'}, "linked", "undone", ""),
    ({"files_changed": 5, "reverted": '["a","b"]'}, "linked", "2 of 5 undone", ""),
    ({"files_changed": 5}, "linked", "on disk", ""),
])                               # first match wins, in this order

def test_turn_and_later_subagent_window_share_one_row():
    assert title == "5 changed, then 2 by sub-agents, tldw_chatbook"

def test_files_skip_superseded_runs_and_rows_with_no_change_and_no_error(): ...

def test_newest_first_by_reply_then_own_time_then_reply_number(): ...

def test_reply_label():
    # today "reply at 14:02"; other days "reply Dec 22, 14:02" (local time);
    # temporary chat "reply 3"; None "source reply unknown"

def test_more_than_fifty_rows():
    assert len(state.rows) == 50 and state.summary == "63"
    assert "13 older not shown" in state.notice

def test_empty_failed_and_tracking_off_notices_are_separate_lines():
    # nothing listed + a failure must NOT say "No outputs in this conversation yet."

def test_hostile_titles_are_one_plain_line():
    # "[/] [b]x", "a\nb", 500 characters -> one line, text unchanged apart from whitespace and length

def test_rows_are_never_clickable_or_cancellable(): ...
```

- [ ] **Step 2:** `RUN Tests/Chat/test_console_outputs.py` → FAIL with `ModuleNotFoundError`.
- [ ] **Step 3: Implement.** `primary_text` is kind and title; `secondary_text` is `status · reply label`. Reuse `_collapse_whitespace` from `console_save_targets.py` for titles. An image or video title is its prompt. A malformed `reverted` value counts as nothing undone. No Textual import.
- [ ] **Step 4:** Same command → PASS.
- [ ] **Step 5:** Commit `feat(console): project conversation outputs into rows (TASK-38935)`.

### Task 3: Read the six owners

**Files:**
- Create: `tldw_chatbook/DB/conversation_output_queries.py`, `tldw_chatbook/Chat/console_outputs_reader.py`
- Modify: `tldw_chatbook/Chatbooks/artifact_registry_snapshot.py`; `tldw_chatbook/DB/AgentRuns_DB.py:1519` (add `ar.assistant_message_id` to the existing SELECT line, no new line)
- Test: `Tests/Chat/test_console_outputs_reader.py`, `Tests/DB/test_conversation_output_queries.py` (new)

**Interfaces:**
- Consumes: everything Task 2 produces
- Produces:

```python
# DB/conversation_output_queries.py
def reply_times(db: CharactersRAGDB, conversation_id: str) -> dict[str, str]        # id -> timestamp, not deleted
def linked_notes(db: CharactersRAGDB, conversation_id: str) -> list[dict[str, Any]] # id, title, created_at, message_id

# ChatbookArtifactSnapshot
def records_for_conversation(self, conversation_id: str) -> list[dict[str, Any]]

# Chat/console_outputs_reader.py
@dataclass(frozen=True, slots=True)
class OutputsRequest:
    session_id: str
    conversation_id: str | None       # saved conversation, None in a temporary chat
    run_conversation_id: str          # saved ID, else session ID: how runs and Canvas are keyed
    workspace_id: str
    temporary: bool
    branch_ids: tuple[str, ...]       # store.canvas_active_path_message_ids(session_id)
    reply_ids: tuple[str, ...]        # the assistant replies within branch_ids
    known_ids: frozenset[str]         # temporary chat only: every message ID on any branch
    unsaved_ids: frozenset[str]       # saved chat only: branch IDs without a saved row yet
    images: tuple[MediaFact, ...]
    videos: tuple[MediaFact, ...]

@dataclass(frozen=True, slots=True)
class OutputsSources:
    chat_db: Any; notes_db: Any; runs_db: Any; canvas: Any
    video_store: Any; chatbooks: Any; registry: Any   # any may be None

def read_outputs(request: OutputsRequest, sources: OutputsSources) -> OutputsSnapshot
```

- [ ] **Step 1: Write the failing query tests.** `linked_notes` returns 63 of 63 notes, skips deleted notes and deleted keywords, and does not match `conversation:<id>x`. It never selects `content`. Capture both query plans with no `sqlite_stat1` and assert they use `idx_msgs_conv_ts` and `idx_notekw_kw`.
- [ ] **Step 2: Write the failing reader tests** with real owners, one test per row of this table:

| Owner | Cases |
| --- | --- |
| Images | saved, temporary, no data, user attachment not listed |
| Videos | file in the store `temporary`; recovered copy `saved`; file deleted `missing` |
| Canvas | saved and temporary; two revisions give one row; Canvas on another branch not listed; `canvas=None` gives no rows and no failure; empty branch is not read |
| Files | linked, unlinked and missing folder; Change Review off gives `tracking_off=True` and still lists earlier rows; consent unavailable gives `File changes` failed |
| Notes | link written by Task 1's real save is found after reopening the database; deleted note not listed |
| Chatbook | exact `metadata.conversation_id`; old in-memory message ID gives an unknown reply |

```python
def test_canvas_is_read_while_a_reply_is_streaming():
    # unsaved_ids holds the live reply; earlier Canvas listed; failed == ()

@pytest.mark.parametrize("broken", ["Images", "Videos", "Canvases", "File changes", "Notes", "Chatbook artifacts"])
def test_one_broken_source_is_named_and_the_others_still_appear(broken):
    assert snapshot.failed == (broken,) and len(snapshot.entries) == 5

def test_reading_changes_no_database_or_file():
    # hash every file under the profile except -wal/-shm, plus a dump of each database, before and after
```

- [ ] **Step 3:** `RUN Tests/Chat/test_console_outputs_reader.py Tests/DB/test_conversation_output_queries.py` → FAIL with `ModuleNotFoundError`.
- [ ] **Step 4: Implement.**
  - Build `Replies` first: `reply_times` for a saved chat, `known_ids` for a temporary one. `on_branch` is membership in `branch_ids`; `ordinal` is the position in `reply_ids`. If `reply_times` fails, branch membership is unknown, so return every source as failed and no rows.
  - Canvas scope: `CanvasScope(session_id, run_conversation_id, <branch_ids without unsaved_ids>, None, None, run_id=str(uuid4()), ephemeral=temporary)`.
  - Folder state: a root equal to or inside a locator from `registry.list_folder_bindings(workspace_id)` is linked; that binding's `MISSING` status is missing; `BLOCKED` or no match is unlinked.
  - Tracking is off when `change_review_enabled_globally()` is false or `read_change_review_consent(workspace_id).state` is `DISABLED`.
  - Wrap each database in `operation_owned_connection(db, read_only=True)`. Catch `Exception` per source; log the source name and exception type only, never titles or paths.
- [ ] **Step 5:** Same command plus `RUN Tests/Architecture/test_module_size_ratchet.py Tests/Architecture/test_bare_store_offload_census.py Tests/Chat/test_change_turn_tracking.py` → PASS.
- [ ] **Step 6:** Commit `feat(console): read conversation outputs from their owners (TASK-38935)`.

### Task 4: The panel section

**Files:**
- Create: `tldw_chatbook/UI/Console_Modules/outputs_section.py`
- Modify: `Chat/console_rail_state.py` (`CONSOLE_OUTPUTS_DISCLOSURE_ID = "outputs"`, `outputs_open: bool = False` everywhere `tools_open` appears), `UI/Console_Modules/right_rail.py`, `inspector_data.py`, `message.py`
- Test: `Tests/UI/test_console_outputs_section.py` (new); `Tests/Chat/test_console_rail_state.py` (add the key to the pinned dict)

**Interfaces:**
- Consumes: `OutputsRequest`, `OutputsSources`, `read_outputs`, `outputs_section_state`, `OUTPUTS_SECTION_ID`
- Produces: `sync(screen) -> None` (cheap, called on each Console sync), `request_refresh(screen) -> None`, `handle_toggled(screen, *, open: bool) -> None`, `sync_visibility(screen, *, rail_state) -> None`; `ConsoleInspectorRail.ensure_outputs_section(*, outputs_open: bool | None = None)`; widget `#console-outputs-section`

- [ ] **Step 1: Write the failing mounted tests**, using `make_console_pilot` and `_console_pilot_with_temp_db`'s pattern:

```python
async def test_section_sits_below_tools_and_starts_collapsed_with_no_count(): ...
async def test_nothing_is_read_while_the_panel_or_section_is_closed(): ...
async def test_opening_reads_off_the_ui_thread_and_open_state_is_remembered(): ...
async def test_mixed_kinds_empty_tracking_off_and_over_fifty_rows_paint(): ...
async def test_switching_chats_during_a_slow_read_never_shows_the_old_chats_rows(): ...
async def test_only_the_last_of_several_overlapping_reads_is_shown(): ...
async def test_branch_switch_finished_reply_console_save_and_refresh_each_read_once(): ...
async def test_streaming_a_reply_triggers_no_read_until_it_finishes(): ...
async def test_refresh_is_keyboard_reachable_and_rows_ignore_enter(): ...
async def test_markup_in_a_title_paints_literally(): ...
```

- [ ] **Step 2:** `RUN Tests/UI/test_console_outputs_section.py` → FAIL (no `#console-outputs-section`).
- [ ] **Step 3: Implement.**
  - Mount: `ConsoleInspectorSection(title="Outputs", section_id="outputs", view_all_label="Refresh", collapsible=True, open=…, id="console-outputs-section")`, lazily, after `#console-tools-section`, by the same route as `ensure_tools_section`.
  - Events: `ConsoleInspectorRail` handles `CollapseToggled` and `ViewAllRequested` for `section_id == "outputs"` only and stops them, so `chat_screen.py` does not change. Mark Refresh busy with `set_view_all_busy` until the read lands.
  - Hooks: call `sync_visibility` from `sync_tools_rail_visibility`, and `sync` from `sync_tools_from_screen_state` and `resume_tools_inspector`, outside their Tools-only conditions.
  - `sync` compares `(session_id, conversation_id, store.active_leaf(session_id), workspace_id)`. It reads when that changes and no reply is running, or when a run ends. A session change clears the rows at once. It must not walk the message list unless it is going to read.
  - Take the request on the UI thread, then `screen.run_worker(..., group="console-outputs", exclusive=True, exit_on_error=False)` around `asyncio.to_thread(run_finite_local_worker, read_outputs, request, sources)`. Before showing, check a read counter and all four captured values.
  - Sources: `store.persistence.db`; the Notes service's already-open `unified_db_template`, never `notes_db()`, which can create a handle; `_review_selection_agent_runs_db(screen)`; `runtime.canvas_controller`; `app.generated_video_store`; `app.local_chatbook_service`; the workspace registry.
  - Video IDs use `ConsoleVideoController._video_storage_message_id`.
  - Each successful note or Chatbook save in `message.py` calls `outputs_section.request_refresh(self._screen)`, imported inside the function.
- [ ] **Step 4:** `RUN Tests/UI/test_console_outputs_section.py Tests/UI/test_console_right_rail.py Tests/UI/test_console_inspector_section.py Tests/UI/test_console_tools_inspector_wiring.py Tests/Chat/test_console_rail_state.py Tests/Architecture/test_screen_size_ratchet.py Tests/Architecture/test_module_size_ratchet.py Tests/Architecture/test_bare_store_offload_census.py` → PASS.
- [ ] **Step 5:** Commit `feat(console): show conversation outputs in the right panel (TASK-38935)`.

### Task 5: Guides, live run and final checks

**Files:**
- Modify: `Docs/User_Guide/console.md` (Inspector rail), `Docs/Architecture/artifacts.md`, `Docs/Architecture/console.md`, `backlog/tasks/task-38935*.md`

- [ ] **Step 1:** Document what is listed, each status in plain words, that older notes without a link are not listed, and that nothing is acted on from here. No "Verified against" paragraph.
- [ ] **Step 2: Live run** in a separate test profile, full screen, with the `verify` skill's method. Save a note and a Chatbook, make a Canvas, change a file in a linked folder, unlink the folder, switch branch, restart. Capture the panel each time and compare with the design's sketch. Confirm the real profile's files are unchanged.
- [ ] **Step 3: Checks.** `PYTHON=$B/python ./scripts/preflight.sh`; `PATH=$B:$PATH $B/python Tests/lint/ruff_gate.py`; `$B/ruff check --select F tldw_chatbook Tests`; start-up import and CSS bundle tests; all test files named in Tasks 1–4 together. Expected: all pass. If the diagnostic inventory drifts, read the named rows before regenerating it.
- [ ] **Step 4:** Tick the acceptance criteria and Definition of Done, add Implementation Notes, set the task to Done.
- [ ] **Step 5:** Commit `docs(console): describe conversation outputs (TASK-38935)`. Do not push or open a pull request without the owner's word.
