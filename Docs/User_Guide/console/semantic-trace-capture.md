# Console semantic trace capture

## What is saved

With **Capture On**, Console keeps a local, read-only account of each provider
call so the Conversation Inspector can explain what the model was given and
what came back. The saved conversation remains the source of truth for ordinary
messages: a trace points to immutable message revisions instead of saving the
whole transcript again on every send.

Provider-only material has no transcript row to point at. Rendered project
instructions, RAG or memory context, tool schemas, tool arguments and results,
provider transformations, and unmatched responses are filtered and saved once
as trace artifacts. This includes automatic `AGENTS.md` and `AGENTS.override.md`
context: each captured call preserves the instructions supplied to that call,
even if the file changes or project instructions are later disabled. These
instructions do not become saved user messages. Repeated calls reuse artifacts
where possible.

A trace describes the final semantic values handed to Chatbook's provider
adapter. It is not generally a byte-for-byte HTTP log: provider-library framing,
retries below that boundary, and provider-side transformations may not be
visible. Every known omission, mask, truncation, corruption, or capture failure
is shown as such; Console does not invent missing history.

## Capture On, Capture Off, and temporary chats

Capture is on by default for saved chats. Change the global default in **F4 >
Console Behavior**, or press **c** in a live Trace to choose **Next send**,
**This conversation**, or **Global default**. Capture Off affects future calls
and does not delete existing trace history.

A `UserPromptSubmit` run hook's injected context is sent while Capture is On
too, and the trace records it as a *hook context* part of the turn that sent
it. A later message does not send that context again, so its trace does not
show it; the earlier turn's trace keeps it. See
[Run hooks](agent-runs-and-tools.md#run-hooks--your-own-commands-at-session-lifecycle-points).

A temporary chat records no traces unless you turn Capture on for it. Until
then its sends go to the provider with Capture Off and never stop to ask,
and the status strip shows **Temporary · not saved · traces off** (its tab's tooltip ends with the same words). To save the chat,
activate that segment or choose **Save chat** in the composer **Menu**. From
its next send the saved chat follows its own Capture
choice (**This conversation** in Trace Privacy), or the global default when it
has none; the sends it made while temporary keep no trace. The Menu row says
which: it reads **Save chat (enables capture)**, with the hint "records no
traces until saved", only when saving will turn capture on. With the global
default Off, or Capture Off chosen for this conversation, it reads **Save chat**
and its hint says saving keeps traces off; a saved chat with no Capture choice
of its own still follows the global default if you change it later. A
one-time **Next send** choice is kept when you save and decides that one send,
so when it differs the hint says so instead: "once saved, only your next send
is traced", or "once saved, traces start after your next send".

A message whose send was refused before it was accepted is not saved with the
chat, because it was never sent. It is lost when you close the chat, and a
notice after **Save chat** or **Save & Send** says so. The note that says why it
was refused is saved. To keep the message, send it again.

A message whose send is still being checked ("Validating provider"), or is held on
a card for your choice, is not saved with the chat either, because it is not sent
yet. It is saved as soon as its send is accepted, and a notice after **Save chat**
says so. If you close the chat first, or the send is refused, it is not saved.
Notes that appeared under it while it was waiting, such as a command's answer, are
not saved.

If you turn Capture On for a chat that is still temporary, a send pauses
before the provider, because a Capture On call needs a durable owner: every
send while **This conversation** is On, or only the next one when you chose
**Next send**. While a send would pause, the status strip (and the tab's
tooltip) reads **Temporary · not saved · capture on**; it goes back to
**traces off** when you set Capture back, or once a **Next send** choice is
spent (**Send without capture** spends it; **Cancel send** keeps it). The
transcript shows
**Save chat to capture this send** with **Save & Send**, **Send without
capture** and **Cancel send**. **Save & Send** saves the current lineage and
its trace ownership, then sends that message. It sends nothing, and says why, when
that message is not the last one shown or **Continue** was already used after it.
**Send without capture** sends
that one message with Capture Off; **Cancel send** puts the message back in the
composer with any attachments it carried. While the card is on screen, the
queue shelf does not list the send as unsent. Temporary trace and fork state can stay
coherent while the app is running and while you switch chats, but it is not
restart-durable until saved.

If the pre-send trace reservation fails, automatic dispatch stops. Retry the
reservation or explicitly send that one call with Capture Off. A failure after
provider dispatch cannot discard the provider result; the Inspector reports an
incomplete or interrupted trace boundary.

A send whose trace record cannot be saved stops before the provider is
contacted. The transcript shows a **Trace capture blocked** callout at that
turn ("Problem: This send's trace record could not be saved." / "Impact: The
provider was not contacted.") with **Retry capture**, **Send without capture**
and **Cancel send**. Until you choose one, the header reads **Blocked**, the
run chip and the Inspector's **Run** line read `Blocked — trace not saved`,
and a message you send in the meantime is held on the shelf above the
composer as `Not sent: Last send is blocked; resolve it first` with
**Restore** (back to the composer) and **Discard**. The shelf holds one such
message; a further one stays in the composer. Chats with a system
prompt, a character, or a `/generate-image` result capture and send normally,
including chats with project instructions (AGENTS.md) or prompt mix-ins: the
image's text, as the provider receives it, is recorded as part of the next
message's call. Deleting a message, a reply or the image does not stop
capture: your next messages are captured, also when you delete the reply of
the message you sent right after deleting a message, in chats with project
instructions (AGENTS.md) or prompt mix-ins as in other chats.

When the trace record fails *after* the message was saved, the callout stays
until that send finishes. If **Send without capture** then finds the provider
not ready, it says so on the callout and leaves the send paused with the same
three choices; nothing is sent twice, and your Capture Off choice still
applies when you choose it again once the provider is ready. If you press Stop
while the record is still being saved, the turn ends as stopped and no callout
appears.

A queued message, or a message an agent sends to start a chat, has no callout
to wait on. If its trace record fails after the message was saved, its reply is
marked failed ("Accepted turn failed before provider dispatch.") and, for a
queued message, the queue stops. You can then send the next message in the same
chat; if the queue stopped with messages still in it, press **Resume** first. If
the failed reply cannot be saved either, the chat shows response recovery
instead: choose **Retry response** or **Discard** to go on. **Retry response** is
disabled, with the reason, when the request [cannot be rebuilt
exactly](chat-basics.md#recovering-an-interrupted-response). If you are in
another chat by then, a toast names the chat that needs you (see
[Background & parked runs](agent-runs-and-tools.md#background--parked-runs)).

When the provider answers with an error such as HTTP 429 (rate limited), 500
or 504, Console retries the call automatically. If that retry's trace record
cannot be saved, the retry is not sent, and the callout leads with the
provider's error instead: for example "OpenAI returned HTTP 429 (rate limit
exceeded)", with "Impact: OpenAI was contacted; no reply arrived" and a note
that the automatic retry was not sent. **Retry** is the first action there.
Otherwise the Impact line says what is known about this send: "The provider
was not contacted", "The provider was contacted earlier in this send; this
request was not sent", or "It is not known whether the provider was
contacted". On this callout:

- **Retry** (or **Retry capture**) sends the turn again with capture on. When
  Console cannot confirm whether the failed retry left a trace reservation
  behind, it says so on the callout ("Trace capture could not be confirmed for
  this send ...") and sends nothing; **Send without capture** then becomes the
  first action, and **Cancel send** remains available.
- **Send without capture** sends the turn once with capture off. Your next
  messages are captured as usual: the next one records that turn again, with
  the reply it got, and the failed call stays in the trace as it was. In a
  chat with a pinned response prefill your next message may stop at **Trace
  capture could not start** instead (TASK-42583); **Send without capture**
  sends it.
- **Cancel send** ends the send, even when the trace reservation's state is
  unknown, and puts your message back in the composer, with its attachments, if
  the composer is empty. If you have typed something else there, your message
  and its attachments are kept on the shelf above the composer as
  `Not sent: Send canceled; your message is kept here`, with **Restore** and
  **Discard**, after any message already waiting there. If you changed chats
  right after pressing the button, it goes back to the chat it was sent from.
  Any reservation left behind is closed as not sent by Console's startup trace
  maintenance, once it is a few minutes old. If the chat database cannot be
  written at that moment, the callout says the
  cancellation could not be saved and the send stays paused.

A long chat can outgrow the model's context window when compaction is Off,
or when you answer the compaction hold with **Send without compacting**.
Console then leaves the oldest messages out of the request, and the
transcript notes "Earlier messages were trimmed to fit the model's context
window (N dropped)." The trace cannot record a request that leaves out
history it already recorded, so with Capture on that send stops at **Trace
capture blocked**. This happens on the plain provider path: character chats,
a one-time `/prefill` send, and chats with the agent runtime off. (A chat
with a pinned response prefill stops earlier, at its second message; see
**Send without capture** above.) The Problem line names the trim, and **Send
without capture**, the first action, sends the message. (If Chatbook
restarts while the message waits here, it comes back as a recovery card; see
[Recovering an interrupted
response](chat-basics.md#recovering-an-interrupted-response).) **Retry capture**
stops at the same callout, and so does every later message until the chat is
compacted: run `/compact` (or **Compact now** in Chat settings ▸ Context and
memory) before your next message, and that message is sent with the summary
and captured. To keep sending without a trace instead, turn Capture off for
the chat. A chat you compact, with **Compact and send** at the hold or with
Automatic compaction, stays under the window and is captured as usual. Not
yet when the summary has images, or the request starts with more than one
system row or a saved system message: such a chat can still stop here after
compacting (TASK-46521). A
model with no listed context window is budgeted at an estimate: 32,000 tokens
for most providers, 30,720 for an unlisted Google model and 200,000 for an
unlisted Anthropic model. With long messages (about 2,400 tokens each), a chat
outgrows 32,000 tokens at its 13th message.

When Console can prove the provider refused every earlier call of the send,
none of these opens the "Response delivery status is unknown" panel. That panel is for a request
that may have reached the provider without a known outcome: if the provider
already answered an earlier call of the same send (for example a tool step)
and a later call's trace record then fails, **Retry** or **Send without
capture** can still lead to it, because replaying the turn could repeat work
the provider already did.

A timeout or synthetic error status is not proof of rejection. Missing HTTP
response or retry-history evidence also keeps delivery uncertain, including
provider adapters that discard that evidence when sanitizing their errors.

If an interrupted tool run leaves a pending response after reopening the
conversation, **Discard** retains the user message and earlier trace history.
The next question can use Capture On again when that discarded response has an
unambiguous saved owner, including after earlier failed follow-ups have also
been discarded. Discard does not replay or undo tools from the old run.

A tool run that has already settled as Failed with an empty reply can also be
followed by a captured send, including after successful Capture Off replies.
That includes a run whose last model call failed with a provider error before
any reply arrived, for example a 503 that outlasted the automatic retries.
Console verifies the saved message chain and the closed run before continuing;
earlier captures remain unchanged. Active attempts, partial replies, or history
that cannot be verified still require recovery rather than automatic dispatch.

Models may include planning text before a tool call. That text stays in the
captured request alongside the tool call.

### What a fork inherits

A chat made with **Fork chat** starts with the **This conversation** choices of
the chat it was forked from, for both Capture and **Mask detected PII in
traces**. Fork a chat with Capture Off, and the fork records no traces either,
even when the global default is On. A temporary fork has the same choices and
keeps them when you save it.

A chat that has no choice of its own gives its fork none. A saved fork then
follows the global default; a temporary one records no traces until you save it,
like any temporary chat.

The choices are copied once: changing them later in one chat does not change
the other. A one-time **Next send** choice stays with the original chat. If the
original chat's choices cannot be read, **Fork chat** is unavailable and says
so; open Trace Privacy to read them again.

A chat the agent creates with the `fork_chat` tool copies these choices the same
way. If they cannot be read or saved, no chat is created. A chat made with
`new_chat` is not a fork: it follows the global default until you set its own.

## Safe and Full are views of one trace

**Safe** and **Full** no longer choose how much history is stored. They are local
viewer and export profiles over the same filtered trace:

- **Safe** shows the transcript context and structural facts while keeping
  provider-only, tool, instruction, RAG, and similar high-disclosure bodies
  collapsed or summarized.
- **Full** can reveal all non-credential content that survived the capture-time
  policy. Opening, copying, or exporting sensitive Full sections requires an
  explicit confirmation.

Changing the viewer never rewrites the trace. Imported or shared traces are
read-only. Historical trace is also never editable: the viewer can inspect,
filter, search its permitted projection, copy, export, or purge ownership. It
cannot alter what a past provider call received.

In **F4 > Console Behavior**, select **Full** in **Trace viewer**, then activate
**Apply exchange capture**. Read the disclosure and choose **View Full** to save
that choice. **Escape** or **Keep Safe** cancels the change without changing the
saved viewer. Capture and PII masking remain separate choices.

If a save fails, restore access to the configuration file and apply again. If
Settings reports that the configuration changed, use **Diagnostics > Reload
Config** (or **t**, Validate and Reload), return to Console Behavior, review the
reloaded choices and retry. A successful choice is restored when Settings is
reopened. Changing to Full does not recover content already removed by masking.

## Credentials and optional PII masking

Credential filtering is mandatory in both views. Known credential fields,
nested credential fields, URL user information, query strings, fragments, and
recognized secret formats are removed before persistence. A filtering failure
stores an unavailable marker, not raw fallback data. No detector can guarantee
that an arbitrary secret typed into ordinary prose will be recognized, so treat
Full output and exports as sensitive.

Opening a shared Trace bundle made by an older version, or an older
`tldw-trajectory` file, applies today's rules: any value they treat as a
password or key is masked as the file loads. The file itself is not changed.
When a file cannot be opened, the **Import failed** notice masks any value it
quotes from the file the same way, and shows brackets in it as plain text.

**Mask detected PII in traces** is optional and off by default. It applies to
future calls at the selected scope and is irreversible for provider-only trace
artifacts. For saved conversation messages, the trace stores masks over the
referenced revision; it does not rewrite what you see in the conversation.
Both Safe and Full apply the frozen credential and PII policy of each call.

### Custom PII patterns

Advanced users can add application-specific PII patterns in the configuration
file. Each ruleset has an opaque UUID revision. Change that revision whenever a
pattern, flag, category, or enabled state changes; reusing one revision for
different rule content disables the custom rules rather than silently changing
the meaning of an existing trace policy.

```toml
[console.trace_custom_pii_rules]
version = 1
revision_id = "11111111-1111-4111-8111-111111111111"

[[console.trace_custom_pii_rules.rules]]
id = "customer-id"
label = "Customer ID"
category = "customer_id"
pattern = '''customer-[A-Z]{8}'''
flags = ["ignorecase"]
enabled = true
priority = 10
```

Rule IDs and categories use lowercase letters, numbers, hyphens, or
underscores. Supported flags are `ascii`, `dotall`, `ignorecase`, and
`multiline`; put flags in the list instead of embedding them in the pattern.
Patterns that can match without consuming text, including zero-width
lookarounds and optional-only expressions, are rejected before worker launch.
Settings reports enabled, disabled, and rejected rule counts plus content-free
error codes. It never includes the pattern or matched text in diagnostics.

Custom patterns never run in the Console process. One disposable worker handles
the whole capture component, with a 500 ms deadline, 1 MiB input and output
caps, at most 512 text fields, 64 rules, and 10,000 candidate matches. The
worker also applies CPU, output-file, and memory resource limits where the host
operating system supports them. Invalid input, a crash, malformed output,
resource exhaustion, or catastrophic backtracking omits the affected component
with a content-free reason code. The rest of the saved trace remains viewable,
copyable, and exportable.

Pictures are not searched for PII, by the built-in or by custom rules, and do
not count toward the 1 MiB input cap.

Pattern text remains only in the user's settings and bounded process memory.
Durable traces store the opaque ruleset revision, irreversibly masked artifacts,
and content-free codepoint spans. Once those masks exist, later viewing and
export do not rerun or require the custom pattern. Saved conversation text is
still unchanged.

## Edits, regeneration, retries, compaction, and forks

Trace history follows the provider-visible history, not just today's active
transcript:

- Editing or deleting a referenced message preserves the needed old revision
  once before changing the live message.
- Retries, failures, stops, and tool-loop calls are separate call boundaries.
  Abandoned variants remain identifiable.
- A llama.cpp stream that returns no text is asked once more without
  streaming, as its own call. When that resend answers, including with a tool
  call, the run continues from its reply with capture on.
- When an agent run switches to a provider from `[console]
  agent_fallback_providers`, the trace keeps the failed calls and records the
  fallback provider's calls after them, each with its provider and model. The
  fallback carries the run's history and tool results. When the fallback
  provider needs them in another form, its first call records that rewrite:
  the run's earlier tool calls in its own tool-call format (for example, tool
  calls a model wrote as text, sent natively), and no system prompt in the
  message list when it takes the system prompt separately (a llama.cpp server
  falling back to a hosted provider). The earlier calls keep their requests
  as they were sent. Only the run's own tool calls and that system prompt can
  be rewritten this way, at most 256 rows.
- After a llama.cpp run has fallen back to a hosted provider, your next
  message to the llama.cpp server is captured: its first call puts the system
  prompt back as the first message, and the trace records it there. The same
  holds when you switch a captured chat from a hosted provider to a llama.cpp
  server. Only a message's first call, or the first call of its **Retry**, can
  do this; an automatic retry, a fallback or a tool call cannot.
- Switching a captured chat from a llama.cpp server to a hosted provider is
  captured too, with or without project instructions (AGENTS.md): the
  message's first call drops the system prompt from the message list, since
  the hosted provider takes it separately, and the trace records the
  removal. Earlier calls keep the system prompt as they sent it, and
  switching back to llama.cpp puts it back, as above. Here too only a
  message's first call, or the first call of its **Retry**, can do this.
- **Edit & resend**, **Regenerate** and **Continue** are captured as calls of
  their turn, with or without project instructions (AGENTS.md) and with prompt
  mix-ins, on the agent path and on the plain provider path. The action's call
  records its turn again from your message: the edited message for Edit &
  resend, or the message that the replaced or continued reply answers. A
  Continue's call also records the reply it extends and Console's "Continue and
  extend the selected message." instruction after it. Earlier calls keep their
  requests and replies, so a regenerated turn lists both calls. Your next
  message is captured as usual, also when the action's own reply failed (even
  with the partial text of a reply that stopped mid-stream, which is not sent
  again), and an action on the turn after a failed reply is captured too, and
  so is your message after that action. If the
  trace refuses the action before anything is sent, the action is undone: its
  empty reply (and, for Edit & resend, the edited message) is removed, the
  transcript is as it was, and Console says "Not sent: trace capture could not
  start. Choose Capture off for the next send, or turn Capture off for this
  chat." (for Edit & resend, also "Your edit was not kept."). A one-time **Next
  send** choice stays set, and your next message is captured as usual. On the
  agent path the Run log still lists the failed run. If an earlier request of
  the action had already been sent (a tool call, say), the reply is kept and
  stops with "Trace capture could not be saved, so this reply stopped." (for
  Regenerate, which shows the earlier reply again: "Trace capture could not be
  saved, so the regenerated reply stopped. The earlier reply is shown."); your
  next message is captured as usual. The same holds after the emergency stop or
  the turn budget ends an action's run right after a tool call. Rarely the reply
  is kept although nothing was sent. If the trace cannot tell whether the
  action's call was reserved, or could not settle its reservation, later
  captured messages may stop at **Trace capture could not start** until Console
  restarts (after an Edit & resend they do; after a Regenerate or Continue with
  project instructions on the agent path, too), and **Send without capture**
  sends them. Even when your next message goes out, a further Regenerate of that
  turn is not sent (and is undone) until Console restarts, and neither is a
  Continue right after a kept Regenerate. A Continue of that turn after a kept
  Continue, or once a later message was sent, continues a reply that is no
  longer the chat's last message, so it sends with capture off; an Edit & resend
  of the turn is captured as a new turn. Otherwise, if only the undo could not
  be saved, your next message after a Regenerate or Continue is captured as
  usual; after an Edit & resend it may stop at **Trace capture could not
  start**, and **Send without capture** sends it. **Resend** of a broken turn
  that starts again from your message is captured the same way, also when the
  turn's last request may have been answered (you discarded it after a crash, or
  stopped it), but not for a skill with `context: fork` in a chat with earlier
  messages, once anything in it was captured (see below). An action that follows the chat's Capture setting,
  captured or not, uses up the one-time **Next send** choice as a send does. After a Regenerate sent with Capture off
  (a one-time **Next send** choice, or the chat's Capture turned off for it),
  in a chat with project instructions on the agent path, your next message may
  stop at **Trace capture could not start**; **Send without capture** sends it.
- Some actions still send with capture off, whatever the Capture setting: Edit
  & resend, Regenerate and a Resend that starts again from your message in a
  chat with a pinned response prefill (they send the prefill; a plain Continue
  sends none and is captured), any of these and Continue in a chat whose
  provider replays its own reasoning checkpoints (Kimi), and Continue of a
  message that has later messages after it (its reply is added at the end of
  the chat). These leave a one-time **Next send** choice of Capture on for your
  next send. After a Continue of a message with later messages your next
  message is captured as usual, with project instructions too. In a chat with
  a pinned response prefill it may not be (TASK-42583): after Edit & resend the
  next message stops at **Trace capture could not start**, and after a
  Regenerate the next one or the one after it does; **Send without capture**
  sends it. In a temporary chat
  with Capture On, an action that would be captured asks you to save the chat
  or turn Capture off first.
- **Retry** of a failed reply, **Retry anyway**, and a **Retry response** that
  rebuilds its request, are captured as a new run of their turn. So is a
  **Resend** of a reply that failed since you opened the chat, which retries
  it in place; any other Resend starts again from your message, as described
  above. The Retry's call records the turn again from your message, so the
  turn lists the failed or interrupted calls, which keep their requests, and
  the Retry. Rows only the failed run recorded, such as its tool calls, are
  replaced, and so are rows of a turn that is no longer on the branch you see.
  Pressing **Retry anyway** closes the interrupted call as delivery unknown.
  Regenerate and Continue of the retried reply, and your next messages, are
  captured as usual. A Retry follows the chat's Capture setting and uses up
  the one-time **Next send** choice, as a send does. If Chatbook closed or
  crashed while a Retry or a Regenerate was out, or you pressed Stop before
  any of a reply arrived, your next message is captured as usual, also after
  several such Stops in a row: it records that turn again. The interrupted
  call stays in the trace; after a crash, Console's startup trace maintenance
  closes it as delivery unknown. Pressing **Retry** or **Resend** first works
  too. After a Continue you stopped before any of its reply arrived, your
  next messages are captured as well, and the stopped Continue stays in the
  trace as delivery unknown. Retry and Resend do not apply to it ("Only failed
  messages can be retried.", "Only the last broken turn can be resent."), and
  a Regenerate of that reply is not sent ("Not sent: trace capture could not
  start ...") while its turn holds the stopped call: send your next message
  instead. **Compact now** right after such a Continue changes nothing: your
  next message skips the stopped Continue's empty reply, which stays in the
  trace as it was, and is captured, and so are the messages after it. A
  message you send with Capture off right after a Stop changes nothing, with
  one exception: after a stopped message (not a Continue) in a chat with
  prompt mix-ins, your next captured message stops at **Trace capture could
  not start**.
  **Send without capture** sends it, but the next captured message stops
  again, and a Continue or Regenerate of the last reply is not sent. To clear
  it, delete the empty reply the Stop left (or the Capture off message), or
  Edit & resend the stopped message; your next messages are then captured.
  All of this holds for requests whose new rows are your message, its
  project instructions and its prompt mix-ins; other context the request
  carries for its turn may still stop it. In a character chat a captured
  send, Regenerate or Retry carries the instruction that asks for an `Emote:`
  line, as with Capture off, and its trace records that instruction as part of
  the request.
- A Retry that the trace cannot record is not sent: "Not sent: trace capture
  could not start. Choose Capture off for the next send, or turn Capture off
  for this chat." The failed reply keeps its text and its Retry, and a
  recovery card stays as it was (a **Retry response** still offers **Retry
  response**, whether it rebuilds its request, after you reopen the chat or for
  a queued or agent-sent message whose trace record failed, or sends the request
  Chatbook still holds: see [Recovering an interrupted
  response](chat-basics.md#recovering-an-interrupted-response)). That holds for
  a failed reply with later messages after it (yours, or an answered reply,
  such as a Continue of it or a generated image), in a chat
  with a pinned response prefill (a **Retry response** that still holds its
  request is sent), when a plugin's hook adds its own input to the request (a
  run hook's context is sent and captured; see [Run
  hooks](agent-runs-and-tools.md#run-hooks--your-own-commands-at-session-lifecycle-points)),
  when it retries a skill with `context: fork` in a chat with earlier messages,
  when the Retry would replace more than 256 recorded trace rows (those of
  history that Compact now or another branch changed count too), and in a chat
  whose provider replays its own reasoning checkpoints (Kimi) unless the
  Retry's request is exactly the failed one's. (A Resend that starts again
  from your message is sent with capture off with a pinned prefill or in a
  Kimi chat.) In a temporary chat with Capture On, a Retry asks you to save
  the chat or turn Capture off first. If the trace refuses a later call of the
  Retry's run, after a tool, the reply stops with "Trace capture could not be
  saved, so this reply stopped." and keeps its Retry.
- A failed reply that answers no message of yours, such as a goal's first
  reply, or a reply about an agent's result when you have only written to that
  agent, cannot be retried, with Capture on or off: "Nothing to retry: this
  reply answers no message of yours."
- After a **Regenerate** of the latest reply sent with capture off (a one-time
  **Next send** choice), in a chat with project instructions (AGENTS.md, on the
  agent path) or a run hook's context, a new message stops at **Trace capture
  could not start**: the trace never saw the new reply, and it cannot replace
  that turn's context with it (TASK-33620.1.18.1.14). Choose **Send without
  capture**, or Regenerate with Capture on, which is captured.
- The text a plugin's rule, command or skill adds to a message is recorded as
  part of that message, as the provider received it. A rule that is always on,
  a rule you name (`@plugin:rule`) and any text you typed after it are one user
  message in the trace: the rules come first, then your words. A plugin command
  and a skill are recorded as the text they stand for. The transcript still
  shows what you typed.
- A skill that runs on its own text (`context: fork` in its file) leaves the
  chat's earlier messages out of the request on purpose. It is captured that
  way, with project instructions (AGENTS.md) or a prompt hook's context too, and
  so is the message after it. These are still not sent with capture on, so
  choose **Send without capture** or turn Capture off for that send (TASK-49610):
  - Regenerate, Edit & resend, Resend and Retry of such a message in a chat with
    earlier messages, once anything in it was captured, that message included;
  - one sent with a prompt mix-in *and* project instructions or a hook's
    context;
  - one without either, once the chat holds more than 256 recorded rows;
  - the message after it, when the turn before the skill failed;
  - right after it, a Regenerate or Edit & resend of an *earlier* message in a
    chat of more than 256 recorded rows. Send a message first, and it works;
  - probably one with project instructions or a hook's context in a chat whose
    provider replays its own reasoning checkpoints (Kimi).
- **Impersonate** sends with capture off, so the trace has no call for it. A
  citation repair ("Citations repaired") is sent with capture off too; the
  reply it repairs keeps its own trace call. Your next send in the chat is
  captured as usual.
- After Compact now, the next captured send on the Console's default agent path
  records the compacted history as one bounded replacement of the earlier trace
  history, without asking you to choose an action: the conversation memory
  replaces the older turns it summarized. On the plain provider path (character chats,
  or `[console] agent_runtime = false`), a captured send still carries every
  older turn and no memory, so there is nothing to replace (TASK-37417).
  Old trace events are never rewritten.
- One replacement covers at most 256 recorded trace rows. A longer replaced
  history, for example after Compact now in a chat of more than about 128
  exchanges, or Edit & resend on an early message of such a chat, is recorded
  as a chain of replacements of at most 256 rows each. The send is captured
  as usual, and its trace still shows exactly what the provider received
  (TASK-38298). A chain covers at most about 65,000 recorded rows (about
  32,000 exchanges). A longer history, or more than 255 rows kept after the
  rewrite point, still stops at **Trace capture blocked**. The message right
  after a captured fork skill is the exception: it records the whole chat again,
  past those 255 rows too, unless the skill was sent with a prompt mix-in or the
  turn before it failed (TASK-49610). So is the message after one whose own
  text, changed by a skill, plugin, dictionary or world info, left no room for
  the earlier chat. Both also hold for the first message of a chat you fork
  right after such a message.
- A fork shares the immutable trace prefix visible at its boundary and adds only
  its own suffix. The complete inherited history remains coherent in the fork
  without copying the prefix. The fork's first message is captured with project
  instructions too: it records its own instructions in place of the ones the
  source's last turn sent, and the source chat's trace does not change.

Because prefixes are shared, purging the source conversation's trace may not
reclaim history still owned by a fork. Console reports the remaining owners.
There is no lineage-wide one-click purge.

## Sub-agent calls

With Capture On, a sub-agent started during a turn (the `spawn_subagent` tool)
has its provider calls traced too, kept apart from the parent's own calls. In
the Trace (**y** from the transcript), each of them is a **Child call** row
under the turn that started the sub-agent, indented like the turn's other
steps, for example `sub-agent 1 · call 2 · tool loop`. Sub-agents are numbered
within the turn in the order they first called the provider, and calls within
each sub-agent; the parent's own calls never carry this label. The State column
shows how the call ended, **In**, **Cache** and **Out** show that call's own
token counts, and **Enter** opens its model, provider and timing in the
inspector. The sub-agent's run (its **Agent run** row and steps) sits in the
same turn, so starting sub-agents never adds turns to the Trace. **a** and
**s** move to the next and previous child-agent row, including Child call rows.
The **Agent** filter lists each run once; choosing a sub-agent there shows its
**Agent run** row and steps, but not its Child call rows, which the trace does
not tie to a run.

When a sub-agent's preset model fails and the preset lists **Fallback
models**, the sub-agent falls back with Capture on too. The trace records the
fallback's calls as the same sub-agent's, after the failed call, for example
`sub-agent 1 · call 2 · agent first` on the fallback model. The trace tells
targets apart by engine (the provider family) and model, not by server. An
alternate on the same engine and model as the sub-agent's current target, for
example `custom-ep:box-b/qwen` after `custom-ep:box-a/qwen` on two servers of
the same kind, cannot be recorded as a fallback. With Capture on it is listed
as skipped in the sub-agent's steps ("Provider fallback skipped: ... (same
engine and model, not traceable under Capture; turn Capture off to allow
it)"), and nothing is sent to it.

An unfinished sub-agent call never holds up its parent's turn. Child calls of a
turn that is no longer shown (deleted, or replaced by Edit & resend) are left
out. A fork does not carry the source conversation's sub-agent calls, and the
Conversation Inspector shows only the parent's own calls.

## Older captures

Older `message_exchanges` captures remain readable. After the interface is
ready, bounded idle maintenance converts them into isolated, immutable legacy
snapshot traces and removes each old blob only after a verified equivalent read.
The converter does not invent edit, fork, or predecessor relationships that the
old format never recorded. Old Safe aggregate omissions and corrupt data stay
visible as irreversible legacy omissions.

Operators can independently pause normalized writes or normalized reads for a
rollback. Pausing reads retains the compact history; re-enabling reads makes it
visible again. The old repeated-transcript writer is disabled for new calls by
default, while dual-read compatibility remains.

## Export, purge, and physical storage

Copy and export obey the active Safe or Full projection and every frozen mask.
Full copy/export asks for confirmation. Exported files are independent copies;
later trace deletion cannot recall them.

A shared Trace export (**w** in the Trace view) checks that every parent,
source and replacement link names an event in the trace. A link to an event
the trace does not hold (usually one that was never recorded) is cleared and
listed in the bundle's missing metadata with the reason
`reference_not_recorded`, so the rest of the conversation still exports; the
preflight counts such links as unavailable. Chats that answered from staged
Library sources before this check stored such a link on each of those turns.
If the bundle still fails its checks, the dialog says nothing was written and
points you to the app log, which records the full error with the conversation
id; include it if you report the problem. Exporting the same trace again gives
the same result. When the last check finds something that still looks like a
password or key after redaction, the dialog says so instead.

When a trace contains token-level text, reasoning, or tool-call stream events,
Console may store a consecutive run as one compact physical row. This changes
only database layout: the Inspector, replay, copy, and export paths receive the
same individual events, with their original boundaries, identities, order, and
timestamps. Short, mixed, unknown, and older unencoded records remain readable.
If a row claims a packed format that Console does not support, or its contents
do not reconstruct safely, Console reports a format or corruption diagnostic
instead of showing a partial history. Persistence flush boundaries can reduce
the compression ratio but cannot change the reconstructed conversation.

Purge detaches one conversation's trace owner. Background garbage collection
can then remove objects no remaining conversation or fork owns. Logical
reclamation, SQLite free pages, WAL bytes, and the allocated database file are
different measurements: deleting rows does not promise immediate file-size
reduction or forensic erasure.

After a successful logical collection, Console may automatically compact the
database when every configured gate is met. The defaults require an allocated
database of at least 64 MiB, at least 16 MiB and 20% reclaimable free pages, 30
seconds without provider activity, and no active retry delay or other database
maintenance. Console pauses new provider dispatch, waits briefly for active
database work—including direct reads that still have results to consume—across
every in-process connection to that database file, closes those handles,
checkpoints the WAL, verifies free disk space, and runs same-file SQLite
maintenance outside any write transaction. Ordinary work resumes from a
guaranteed cleanup path whether the attempt succeeds, is cancelled, or fails.

Database-size and reclaimable-page thresholds are rechecked from current SQLite
metrics on later maintenance polls. If unrelated activity grows or frees enough
pages after logical collection, Console can reuse that exact completed
collection result; it does not create duplicate collection records merely to
reconsider physical compaction.

**F4 > Privacy & Security** reports content-free physical-maintenance state,
bounded progress, retry reason, and allocated/free byte totals before and after
a completed run. It never shows trace payloads or internal trace identities.
An interrupted app run is recognized after its lease expires; the database is
verified as readable and the work becomes eligible for a later retry. Failures
use bounded backoff rather than forcing maintenance during active use.

Physical compaction can return unused pages to the database file, but it is not
a forensic-erasure promise. Filesystem snapshots, backups, synced database
copies, storage-device behavior, and prior exports can still retain old bytes.

## Related pages

- [Context & RAG](context-and-rag.md) — Conversation Inspector and the model's
  next-send context.
- [Branching & rewind](branching-and-rewind.md) — variants, edits, forks, and
  compaction.
- [Chat basics](chat-basics.md) — selecting messages and opening their actions.
