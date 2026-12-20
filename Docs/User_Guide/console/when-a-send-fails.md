# Console: when a send fails — the short fix for each failure message

Some Console failure messages end with "Help: User Guide ▸ When a send
fails ▸" and the name of one of the sections below. Each section says what
the message means and how to fix it, then points to the full explanation.

## The message is too big for the context window

The message reads "Your message was not sent: … context window …". The
system prompt, tools, attached sources, your message and the room kept for
the reply (**Max tokens**) together need more than the model can take.

- Lower **Max tokens** in Chat settings ▸ Model and generation (**Ctrl+O**).
- If the message says the window is **assumed**, set the model's real window
  in **Settings ▸ Providers & Models** (**F4**).
- Remove attached sources or tools, shorten the message, run **/compact**,
  start a new chat, or switch to a model with a larger window (**Alt+M**).

More: [When a chat reaches its context limit](context-and-rag.md#when-a-chat-reaches-its-context-limit).

## An agent run stopped or got stuck

The message starts "Agent run stuck:" or "Agent stopped:".

- **It kept calling or repeating**: the agent repeated the same tool calls
  without making progress. Say more precisely what you want, or check the
  tool's last result in the transcript.
- **Tool calls were denied**: several calls in a row were refused. Read the
  denial reasons, then approve the call or change the request.
- **Consecutive empty responses**: the model sent nothing twice in a row. A
  reasoning model may have spent its whole reply budget thinking: raise
  **Max tokens** or lower **Reasoning effort** in Chat settings (**Ctrl+O**).
  Check that the tools you expect are on (the status strip's **Tools: N
  ready** chip).
- **Budget exhausted**: raise the limit in **Settings ▸ Console Behavior ▸
  Agent run budget**.

More: [Agent run budget](agent-runs-and-tools.md#agent-run-budget--how-long-and-how-expensive-one-reply-may-get).

## The agent cannot use your folder

The Tools list shows a file tool as locked, because no folder is attached
to this chat or the folder is read-only.

- Switch the chat to a named Workspace (**Alt+W**); the built-in
  **Default (everyday chats)** has no folders. Attach the folder under
  **Folders** in **Settings ▸ Workspaces**. A new folder is read-only.
- To let the agent write files there, press **Allow write** on that
  folder's row.
- The `fs_*` and Git tools work only in the chat's project folder, and use
  private scratch otherwise. Keep project instructions on, and pick the
  folder when Console asks (it asks when the Workspace has more than one).

More: [Session project folders](sessions-tabs-workspaces.md#session-project-folders).

## The provider stopped sending

The message reads "no reply for N s — the provider stopped sending" or "no
first token after N s".

- Select the failed reply and press **Retry** (**r**). Check that a local
  server is still running.
- A local model may still be loading. Wait longer by raising
  `chat_defaults.first_token_timeout_seconds` in config.toml.
- A reply that pauses for a long time, such as a large file write, needs a
  longer `chat_defaults.stream_stall_timeout_seconds` in config.toml.

More: [When a reply fails](chat-basics.md#when-a-reply-fails).
