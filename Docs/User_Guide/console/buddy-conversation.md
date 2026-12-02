# Reply through a conversation Buddy

Click a conversation Buddy, or press Enter while it is focused, to open its named
conversation over your current destination. The panel shows recent messages,
activity, questions and supported approval cards. A saved inbox conversation can
load here without changing the selected Console conversation or workspace.

The transcript opens at current content. It follows new replies while you are at
the end and preserves your position when reading earlier messages. **Latest**
returns to the end and indicates updates received while you were reading above.
Pending decisions offer a direct jump action without scrolling the entire history.
An empty conversation shows **No messages yet**.

Type a reply and choose **Send**. Replies belong to this conversation even when
Console has another conversation selected. A busy or unavailable conversation
shows its current state instead of sending elsewhere. Closing the panel restores
focus and keeps its private draft for reopening during this app session. A sent
turn keeps running after the panel closes.

Quick replies use plain text. For slash commands, `@` references, or staged
attachments, one-shot prefill and Library evidence, choose **Open Console** and
review those inputs there. Quick replies preserve both the bound conversation's
Console draft and any other visible Console composer.

Questions, tool approvals and skill confirmations use the normal Console decision
cards and permissions. A worktree merge decision offers **Open Console** for its
existing review flow. Finite decision timers run only while their owning decision
can be answered; hiding the panel pauses that time. Explicit Stop and app shutdown
still cancel work.

Where voice capture is available, **Dictate** uses the configured Console speech
input. First use may take several minutes while the speech model downloads or
loads. Choose **Cancel dictation** during preparation to keep your draft. Model
preparation may continue in the background until it finishes or you quit
Chatbook. Once recording starts, choose **Finish dictation**, review or edit the
resulting draft, then **Send**. Dictation does not send or answer approvals
automatically. Closing or covering the panel releases its microphone and
discards unfinished dictation. Workspace inbox interaction has text controls
only.

When Buddy speech is enabled, its Pause, Skip and Mute controls operate the existing
app-owned speech queue. Playback waits during microphone capture. Closing the
panel does not stop accepted work or queued speech. Remote speech destinations
retain their normal confirmation requirements.
