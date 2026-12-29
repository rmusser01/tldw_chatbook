---
target: Console project-work walkthrough (Pac-Man into a folder; non-technical builder + multi-API power user), dev 347ab20d08
total_score: 19
max_score: 40
na_heuristics: 
p0_count: 2
p1_count: 2
target_identity: "file:/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/ux-console-project-1219/tldw_chatbook/UI/Screens/chat_screen.py"
target_fingerprint: "sha256:dae974634c5bd0f994c7f27e402cd41a172cbacd8e803d5f82b686906ebb7959"
target_path: /Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/ux-console-project-1219/tldw_chatbook/UI/Screens/chat_screen.py
timestamp: 2026-12-19T19-31-14Z
slug: tldw-chatbook-ui-screens-chat-screen-py
---
Method: dual-agent (A: isolated design-review subagent over 77 raw captures · B: isolated detector subagent). The evidence also includes:
- a live walkthrough on dev 347ab20d08 (2026-12-19), at 235x52 and 211x44, using a sandboxed scratch profile;
- the user's local Qwen 27B (llama.cpp) behind a logging proxy, plus a scripted stand-in model;
- 5 read-only code-trace subagents, whose findings are cited as file:line.

## Outcome in one paragraph
Goal: ask the Console to build a playable Pac-Man game into `~/Projects/pacman-game`.

**With the real local model: no file, after 6 attempts over about 95 minutes.** Four of the failures are app defects that the code traces confirmed. The rest is the model over-reasoning: about 28 minutes of maze arithmetic, even at reasoning effort "low".

**With a scripted stand-in model, the file did land.** Getting there took all of the following:
- 4 settings on 3 screens;
- a hand-entered context window, plus a Max tokens fix that the app guided well;
- 5 consent or approval prompts.

Even after the write, the user gets no path and no "open it" action.

## Design Health Score
| # | Heuristic | Score | Key Issue |
|---|-----------|-------|-----------|
| 1 | Visibility of System Status | 2 | Run, approval and thinking states are rich. But the chip said "Tools: 3 available" while `tools: []` went on the wire. A 10-minute file write shows no progress at all. The context window read "unknown here", with no warning. |
| 2 | Match System / Real World | 1 | Wording in the path to the goal: "source handoffs, live runs", "root_alias", "Profile: ws-workspace-local-1 · folder-554ec70f8f01", "Root source … 0 bytes", AGENTS.md, Persona memory, and a `.gguf` path as the model name. |
| 3 | User Control and Freedom | 3 | Stop (Ctrl+G) is clean. Approval scopes name how to revoke them. Regenerate keeps variants. But a typed folder path is silently dropped. |
| 4 | Consistency and Standards | 2 | Assistant / Character / Persona / Agent all name one thing. The Workspaces button says "Read-only" next to `[rw]`. Agent tool gates live under an MCP server whose "Off" means something else. `write_file` and `fs_write` overlap. |
| 5 | Error Prevention | 2 | Strong against harm (read-only default, approvals). Weak against slips and doomed sends: runs start on an unknown window, a chat that cannot write is sent without warning, and letter keys fire a paid Regenerate. |
| 6 | Recognition Rather Than Recall | 2 | The key-hint footer and guide lines help. Every fix, though, is a path to remember ("Settings ▸ Tools & MCP ▸ Servers ▸ built-in row ▸ Tool gates"), never a button. |
| 7 | Flexibility and Efficiency | 3 | Alt+M per-chat values with a scope label, the palette, sub-agent provider/model/fallback routing, per-tool permission scopes. |
| 8 | Aesthetic and Minimalist Design | 1 | 17-destination nav, voice toggles in the header, a ~20-item rail, a status strip that overflows even at 235 columns, a 12-item footer. A 6-minute thinking box takes over the transcript. |
| 9 | Error Recovery | 1 | Five failure messages. Four misstate or omit the cause: "stuck", "exceeds model context budget", "no reply for 90 s" (the provider was still sending), "call load_tools alone". The one excellent message (known-window refusal → Ctrl+O, focused field) appears only when the window is known. |
| 10 | Help and Documentation | 2 | F1 and inline guides exist. The Console guide is a 3,399-line spec. No help appears at any failure point. |
| **Total** | | **19/40** | **Poor** |

The isolated design review (Assessment A) scored 21/40. I score 2 lower because of evidence it never saw:
- the stall-watchdog kill, confirmed in code;
- the "stuck" message for an unadvertised tool call;
- the after-write experience: no path, no Open action, a preview that garbles code.

Previous run for this target: 15/40 (2026-09-30, a broader Console review).

## Design Specificity Verdict
**LLM assessment:** Authored, not generic, but for one persona only. Its vocabulary could not be pasted into another product: "Applies to: this chat only", "Next new chat will use…", approval "Effects:" lines, parallel per-tab agents. It is a real local-first agent harness and matches PRODUCT.md's "builder/operator" audience. Past the wizard, internal structure leaks into the interface ("Runtime owner: Workspace registry", rows of snake_case permissions), and live reasoning turns status into log-reading, which PRODUCT.md names as an anti-reference. For the non-technical builder, only the first-run wizard is designed.

**Deterministic scan:**
- `chat_screen.py` and `Widgets/Console/` returned `[]`. A positive control proved Python is scanned, so read that as "no signal for this stack", not a pass.
- The 9 Console TCSS files gave 1 advisory, `design-system-color`: an off-palette `rgb(245,245,245)` at `tldw_chatbook/css/features/_console.tcss:2648` (`.console-composer-menu-item:disabled`). It is real, and the LLM review missed it.
- No false positives.
- No browser overlay applies: this is a TUI.

## Overall Impression
- **The safety model and scope honesty are excellent.** These were good: read-only by default, approvals that state effects, agent-stated reasons, revocation paths, and "applies to this chat only".
- **The path from "build me X and save it" to a file on disk is broken.**
  - For a local reasoning model, four runtime defects stand in the way.
  - For everyone, it takes four settings on three screens, and the Console never offers them.
- **Biggest opportunity: make the request itself the setup.** When the user says "save it in my folder", the transcript should offer the folder, the write grant and the tools in one card, then show the write happening and offer to open the result.

## What's Working
1. **First-run local detection.** It found the server on a known port and grouped it under "Ready on this machine". The summary said honestly what stays off.
2. **Errors with a known window are a model to copy.** "Your message was not sent: … 32,768-token context window is used up … Lower Max tokens in Chat settings ▸ Model and generation (Ctrl+O)" names the cause and the fix, and Ctrl+O lands with Max tokens focused.
3. **Approvals.** They carry the effect ("may modify local data") and the agent's stated reason, with scope choices (Once / Until Chatbook exits / Always) that say how to revoke. Stop and "Response stopped by user" are clean.

## Priority Issues

### [P0] 1. On a local reasoning model, "build it" fails four different ways, and each message hides the real cause
- **What:** each failure comes from a separate defect.
  - **(a) Unknown context window.**
    - The server reports n_ctx 262144, yet Settings says "override · nothing detected".
    - The window is probed only in the background after a send, and the result is kept for 60 s (`Chat/console_provider_gateway.py:4381-4388`, `Chat/console_context_window.py:35,211`).
    - So sends plan at 4,096 tokens (`Agents/first_request_window.py:29,70-79`). Plain chat then gets **zero** tools; full tools get a compact find/load surface frozen at a 3,072-token input ceiling.
    - Two rounds later: "Agent run failed: request exceeds model context budget." (`Chat/console_chat_controller.py:27823`).
  - **(b) Max tokens defaults to 4096 and a reasoning model spends it all on thinking.**
    - The reply ends with `finish_reason: length` and empty content (reproduced with curl).
    - The empty-turn detector reads only text (`Agents/agent_runtime.py:3031-3043`) and retries once, so it takes about 6 minutes to report "Agent run stuck: 2 consecutive empty responses … deterministic fault".
    - Length-aware copy exists, but only for hosted presets (`LLM_Calls/hosted_provider_engine.py:1494-1510`).
  - **(c) A long file write is killed mid-stream.**
    - Tool-call argument deltas are accumulated and never handed to the stall watchdog (`console_provider_gateway.py:7302-7303, 8332, 5182-5185`).
    - So the 90 s watchdog trips while the server is still streaming. The proxy recorded 5 MB over 642 s, with the client disconnecting.
    - The message blames the provider and tells the user to edit config.toml. No test covers this, and no write-progress UI exists.
  - **(d)** "ERROR: call load_tools alone in its own tool batch" is a knock-on effect of (a).
- **Why it matters:** the non-technical user cannot recover from any of these. The power user loses an hour of model time to misleading copy.
- **Fix:**
  - Keep the last verified server window past the TTL, and probe when a model is selected or a session opens. Sends still never wait.
  - Make empty-turn detection aware of `finish_reason=length` and reasoning-only replies, and reuse the hosted copy: "Raise Max tokens".
  - Add a throttled `ProviderToolCallProgress` stream item. It resets the watchdog and drives a "Writing index.html… 42 KB" line.
  - Route every budget refusal through the existing `context_overflow_alert_copy` (`Chat/console_context_budget_copy.py:93`).
- **Suggested command:** /impeccable harden

### [P0] 2. Letting the AI write in your folder takes four settings on three screens; the Console never offers them, and the status chip is wrong
- **What:** the user must complete all of these:
  - a named workspace with the folder added, and Add folder actually pressed;
  - Allow write, in Settings ▸ Workspaces;
  - Full agent tools, in Settings ▸ Tools & MCP ▸ Servers ▸ the built-in **MCP server's** detail ▸ Tool gates (labelled "(next chat)");
  - then a new tab.
- The only signal that something is missing is the model's own refusal. Meanwhile the chip read "Tools: 3 available" while `tools: []` was sent. The chip counts config, not what was actually sent (`Agents/plain_chat_tool_surface.py:495-523`). The Console's only route to the fix is text (`Chat/console_tool_inventory.py:49`).
- **Why it matters:** this is the core job for the "use AI to build stuff" persona, and it is not discoverable from where they work.
- **Fix:**
  - One switch, "Let the assistant create and edit files here". Put it in the New Workspace folder row, and also offer it as a transcript card when a request needs a write. It writes the same keys (folder read-write plus `full_agent_tools_enabled`).
  - Apply gate changes at the next send instead of the next chat.
  - Make the chip honest: "0 tools sent: context window unknown". The `SMALL_WINDOW_NOTE` copy already exists.
- **Suggested command:** /impeccable onboard, then /impeccable distill

### [P1] 3. Creating a workspace loses input and adds ceremony
- **What:**
  - A typed folder path is silently discarded unless "Add folder" was pressed (`Widgets/workspace_create_modal.py:717`). Create reads only the added list. No test pins this.
  - A "Pacman Game Agent" Persona is auto-created, with memory controls shown but disabled (ADR-325).
  - "Send project instructions?" appears before **every** new chat, even with "0 bytes" to send, and shows a raw session UUID (ADR-317; pinned by `test_no_root_still_confirms_before_first_provider_call`). It came up 6 times in this walkthrough.
- **Fix:**
  - Run a pending path through the existing `_add_folder` validation on Create, and also on Enter in that field.
  - Hide the Persona-memory rows unless a saved Persona is chosen.
  - Amend ADR-317: remember the acknowledgement per workspace + folder + destination, use short copy when there is nothing to send, and drop the UUID.
- **Suggested command:** /impeccable distill, then /impeccable clarify

### [P1] 4. Clicking a message turns your typing into commands
- **What:**
  - Clicking a message moves focus to the transcript, because `ConsoleTranscript` has no `FOCUS_ON_CLICK` override. Its bare-letter keys then fire on the selected message (`Widgets/Console/console_transcript.py:2813-2826`).
  - Typing "Projects" ran **r = Regenerate**, a paid 27B call that later failed, and then **e = Edit**, which opened a dialog.
  - ADR-299 keeps the letter keys deliberately for keyboard list mode. The defect is that a mouse click enters that mode.
- **Fix:** set `FOCUS_ON_CLICK = False` on the transcript, as `Widgets/Console/console_session_surface.py:161` already does. A click still selects and shows actions, list mode stays keyboard-only (F6 / j / k), and typing goes to the composer.
- **Suggested command:** /impeccable harden

### [P2] 5. The result isn't treated as something the user built
- **What:**
  - **In replies:** code blocks hide their horizontal scrollbar (Textual's `scrollbar-size-horizontal: 0`), so long lines look cut off. Copy takes the whole message. No message offers copy or save for a single block; "Open in Canvas" exists only for html and mermaid blocks.
  - **After the write:** the result shows a sha256 and a character count, but no folder path and no Open / Reveal action. The file viewer's "safe preview" flattens code into one paragraph with literal `\n`. Six chats share the title "Build me a Pac-Man game I …".
- **Fix:**
  - A scrollbar rule for code blocks in the Console.
  - "Copy code N" and "Save code N…" in More, by extending the existing fence parser (`Chat/console_message_actions.py:166-191`).
  - A file-result card with the full path and Open in browser / Reveal / Preview actions.
  - Line-preserving previews, and auto-titled chats.
- **Suggested command:** /impeccable polish

## Persona Red Flags
- **Non-technical builder ("use AI to build stuff"):**
  - 12 concepts across 5 surfaces just to get a file written.
  - The first "success" was a game pasted inline with "copy this into a file", and its lines were clipped on screen.
  - Every failure was a dead end.
  - They would never type a context window size. With this model they could not have succeeded at all.
  - They got a "Character: Pacman Game Agent" they never asked for, and a consent prompt about AGENTS.md and a UUID on every chat.
- **Power user (multi-API harness):**
  - Real strengths: per-chat model values, sub-agent Provider / Model override / Fallback models in Settings ▸ Agents, and custom endpoints.
  - Ad-hoc routing needs config.toml (`spawn_override_enabled`), and child params follow a 6-layer precedence order.
  - One server on :8080 appears as four "Ready" providers. The first-run per-port merge is not reused in the switcher.
  - The tool schema cost (68 tools, ~13.8k tokens) is never shown before a send.
  - Gate changes apply only to the next chat.
  - The reasoning-effort list offers "high", which this server rejects.
  - The stall timeout can only be changed in config.toml.
  - A context-window override is silently dropped when the endpoint changes.
- **Alex (power user):** the consent prompt on every session; approval needed to *list* a folder he bound himself; gates five levels deep.
- **Jordan (first-timer):** the header "Chat, source handoffs, live runs, and control actions"; the "Esc to type" mode; no next step after any failure.
- **Riley (stress tester):**
  - Typing fires actions.
  - "Failed while hidden … Return to Console" appears while on Console.
  - The quit dialog names "Tab 1" while the tabs show titles.
  - A stale "Not sent" banner stays after a successful send.
  - The UI lags about 10 s while a long thinking box streams.

## Minor Observations
- **Wizard:** the summary shows the internal key "llama_cpp" (load-bearing in `first_run_key_check.py`, so pass `provider=` explicitly). No "Build something" exit. Quick setup has no Tools step. "Nothing to protect" still takes a full step.
- **Status strip:** "May pause to compact" appears twice, from one flag and two segments; tests pin the duplication.
- **Settings:**
  - "1 folders" (`settings_screen.py:21903`).
  - The Env var row flips between "No credential required" and "LLAMA_CPP_API_KEY · not set", because a config reload brings back the template's `api_key_env_var`.
  - "/" jumps to the category filter whenever focus is not in a text field.
- **Workspace Files:** the inspector header says "Read-only access" directly above "pacman-game · Read/write".
- **Approval card:** "Details" is a 3-line raw-JSON pager (`captured_targets`) with no file size and no content preview. Both "Allow once" and "Apply Allow once" appear.
- **Other chrome:** the "up to 3 in parallel" tip stays pinned above every chat. The status strip overflows at both 211 and 235 columns. "Chat 1" appeared twice in the rail on first view.
- **Project folder:** `.agent-runs/` run logs are written into the project folder once it is writable. It gitignores itself, but it is still clutter in the user's folder.
- **Test coverage:** the project-chat UAT (`Tests/QA/test_project_chat_uat.py`) preconfigures the provider, permissions and Full agent tools. CI never walks the friction path this review hit.

## Questions to Consider
- What if "save it in my folder" were itself the permission prompt, one card in the transcript instead of three Settings pages?
- Is the non-technical builder a real target alongside PRODUCT.md's builder/operators? If yes, a focused Build view that hides the cockpit chrome may matter more than any single fix.
- Should the Console's own agent tool gates live under the MCP server (which exists for external clients), or next to the workspace folder they unlock?
- Should a reasoning model's thinking be collapsed by default, with a live "thinking · 4,212 tokens" counter and a "stop thinking, write it" action?
