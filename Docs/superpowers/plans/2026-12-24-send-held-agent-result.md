# Send a Held Agent Result Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let the user send a held agent result to Main, or end its notice, from **View all runs**.

**Architecture:** A user's Send creates a new work chain and one prepared wake attempt that names the held runs. The existing delivery (`_deliver`) runs it with a user-sent flag. The old claims move when the attempt is accepted. Dismiss sets the run's delivery stamp.

**Tech Stack:** Python 3.12, SQLite, Textual 8. No new dependency, no schema change.

**Spec:** [2026-12-24-send-held-agent-result-design.md](../specs/2026-12-24-send-held-agent-result-design.md)

## Global Constraints

- An accepted attempt is never replayed; only a press creates a new one (ADR-135).
- Goal and workflow runs are left out.
- Every pytest run uses a scratch HOME, XDG folders and TLDW_CONFIG_PATH.
- Commits end with the project's attribution trailer.

## Review Focus

- Two quick presses: one turn.
- The turn is refused between the claim and its acceptance: still held, nothing automatic picks it up, also after a restart.
- A second try is blocked after a first that may have reached Main: the warning stays.
- A chat closed, or the app quit, while a send is starting: no hang, result still held.
- One result dismissed or delivered while another of the same chain waits: the notice stays.

### Task 1: Ledger

**Files:** Create `tldw_chatbook/DB/held_results.py`, `Tests/DB/test_held_results.py`; modify `DB/automatic_work.py` (`_accept_attempt_transaction`).

**Produces:**
- `HeldResult(run_id: str, chain_id: str, reason: str, may_have_reached: bool)`
- `held_results(db, conversation_id: str) -> tuple[HeldResult, ...]`
- `prepare_held_send(ledger, conversation_id, *, attempt_id, owner_id, session_id, run_ids, limits) -> AutomaticWakeAttempt`
- `dismiss_held_results(ledger, conversation_id, run_ids) -> tuple[str, ...]`
- `unconfirmed_chains(db, conversation_id) -> set[str]`

- [x] Tests: held by latch, by claim, not while an attempt is open, not for a goal; `may_have_reached` for each case; a send leaves the old claim until acceptance; an abort restores nothing because nothing moved; completion stamps; a second prepare is refused `conversation_wake_active`; dismiss stamps held runs only.
- [x] See them fail, implement, see them pass.

### Task 2: Coordinator

**Files:** Create `tldw_chatbook/Chat/console_held_results.py`, `Tests/Chat/test_console_held_results.py`; modify `Chat/console_fleet_wake.py`, `Agents/automatic_work_runtime.py`.

**Consumes:** Task 1. **Produces:**
- `HeldView(run_ids: frozenset[str], sendable: tuple[str, ...], may_have_reached: bool, refusal: str | None)` with `summary: str` and `send_label: str`
- `held_view(wake, conversation_id) -> HeldView`
- `send_held(wake, conversation_id, run_ids) -> str | None` (`None` once accepted, else why not)
- `dismiss_held(wake, conversation_id, run_ids) -> None`
- `AutomaticWorkContext.user_sent: bool = False`

- [x] Tests: the spec's test list and the Review Focus above, through the real gateway rig.
- [x] See them fail, implement, see them pass, run the wake suites.

### Task 3: View all runs

**Files:** modify `Widgets/Console/console_agent_history_modal.py`, `UI/Console_Modules/agent.py`, `css/components/_agentic_terminal.tcss` (then rebuild the bundle), `Tests/UI/test_console_automatic_work_pause.py`, `Tests/UI/test_console_fleet_history_navigation.py`.

**Consumes:** Task 2. The modal gets `held: HeldActions | None` with `read`, `send` and `dismiss`.

- [x] Tests: mounted Console sends, dismisses; warning copy; a refusal keeps the list open; no buttons without held results.
- [x] See them fail, implement, see them pass.

### Task 4: Documents and gates

- [x] User guide, ADR-135 amendment, TASK-48481 notes.
- [x] Wake, queue, UI and Architecture suites; `./scripts/preflight.sh`; Ruff; code review; commit.
