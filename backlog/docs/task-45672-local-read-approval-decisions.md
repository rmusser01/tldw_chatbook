# Local read approvals and related privacy decisions

[TASK-45672](<../tasks/task-45672 - Remember-an-exact-local-read-in-its-workspace-binding.md>) covers the decision to reuse a local read approval. This reference preserves the wider design agreed during brainstorming. The examples retain their original numbers for lookup. They describe expected behavior across multiple features and are separate from the task checklist.

## Guide

| Area | Original examples |
| --- | --- |
| [Local read matching](#local-read-matching) | 1–3, 5–7, 9, 12–13, 27 |
| [Lifetime, revocation and workspace changes](#lifetime-revocation-and-workspace-changes) | 4, 10–11, 18, 58–70 |
| [Batch decisions and declined reads](#batch-decisions-and-declined-reads) | 8, 71–77 |
| [Conversation history and destination changes](#conversation-history-and-destination-changes) | 14–17, 19–21, 28–30, 85 |
| [Helper assignments and reports](#helper-assignments-and-reports) | 22–26, 78–84 |
| [Notes, search and sync](#notes-search-and-sync) | 31–38 |
| [Export and reimport](#export-and-reimport) | 43–44, 86–88 |
| [Import conflicts and recovery](#import-conflicts-and-recovery) | 45–57 |
| [Backups and restored permissions](#backups-and-restored-permissions) | 39–42 |

## Local read matching

### Reading within the approved range

The approval follows the path and inclusive line numbers across content edits and replacement by a regular file at the same path in the same bound folder. Each read still passes the current access checks. Approving lines 1–40 of `docs/setup.md` covers any read entirely inside that range, including lines 12–18 after an edit to line 12. A request for lines 30–50 crosses the approved boundary and prompts again under Ask. Before the user chooses **Remember this read**, show the path and range with a notice such as “This approval covers later edits and regular files that replace this file at the same path.”

### Reads through the end of the file

An open-ended read can be remembered when the card shows the starting line and explicitly says it includes lines added later. For example, “Allow future reads from line 12 to end of file, including lines added later.” The same notice about later edits and regular replacements applies. The saved range remains open-ended as the file grows. Fixed ranges alone cannot cover an open-ended request, even when they cover every line currently in the file.

### Direct paths

Offer and reuse saved approvals only for direct paths. Treat a redundant leading `./` as the same path within the same bound folder. When the request goes through a symbolic link at the file or an ancestor directory, apply the ordinary read permission and access checks.

### Provider and endpoint

A saved approval is scoped to the provider and endpoint that receive the read result. Show that destination on the card before saving, using a display label that omits credentials. Switching models at the same provider and endpoint preserves eligibility. A read at a different provider or endpoint requires a fresh decision under **Ask** unless that destination already has its own matching approval.

### Delegated reads

A helper evaluates each read under its own current permissions. It may reuse saved coverage for the same file only when its workspace, bound folder, permission profile, provider and endpoint all match the grant. Before saving, the approval card says “Helpers in this workspace using the same bound folder, permission profile and destination can also use this approval. A helper still asks if its own policy requires confirmation.”

### Showing saved approval use

Show a quiet **Saved approval used** label on the existing Console row for each read authorized by saved coverage. Its details show the requested range, the saved ranges that covered it, and the provider and endpoint without credentials. A **Manage approvals** link opens the relevant Settings → Tools & MCP view.

### Examples

- **#1** With Ask in effect and a single saved approval for lines 1–40, reads of 1–40 and 12–18 proceed without another card. Requests for 30–50 or for line 12 through end of file prompt again, even if the file currently ends at line 40. A different path or target binding cannot use the grant.
- **#2** A different workspace with the same relative path and profile, a rebound root, an edited tool contract or an unresolved identity cannot reuse the earlier grant.
- **#3** The approval card and actual invocation agree. Off, the kill switch, explicit confirmation requirements, excluded paths and sensitive-path checks still take precedence over a remembered match.
- **#5** Before saving a grant, the card shows the requested path and line range and states that later edits and regular-file replacements at that path are covered. With lines 1–40 approved, the same eligible read completes without another prompt after an edit to line 12 or after replacement by another regular file at the same path in the same bound folder. A replacement that fails current access checks cannot use the approval.
- **#6** Under Ask, saved ranges 1–40 and 30–50 together cover 20–45. Adjacent ranges 1–20 and 21–40 cover 1–40, but ranges 1–20 and 22–40 leave line 21 uncovered and the same request prompts. With only 1–40 remembered, choosing Allow once for 30–50 leaves the next 30–50 request subject to Ask.
- **#7** Before saving, the card states the matching conditions for helpers and the helper confirmation rule. With lines 1–40 remembered, an eligible helper reading 12–18 can reuse the grant. Changing the workspace, binding, profile, provider or endpoint prevents reuse. A matching helper whose own policy requires confirmation still prompts, and a denied read stays blocked.
- **#9** The card offers Remember this read for an otherwise eligible read from line 12 to end of file when it displays that scope and discloses coverage of later additions. After appending lines, that saved approval covers another read from line 12 to end of file without prompting. Under Ask, a read from line 11 to end of file still prompts when line 11 has no saved coverage.
- **#12** With lines 1–40 of docs/setup.md saved, an eligible read of ./docs/setup.md lines 12–18 uses the approval. Reading an otherwise allowed symbolic link to that file, reading through a linked parent directory, or replacing the approved file with a symbolic link uses the ordinary permission flow and offers no Remember option. A link that fails existing access checks is refused.
- **#13** The card shows the provider and endpoint without credentials before saving the approval. Under Ask, changing only the model at that destination preserves coverage. Switching the provider or endpoint makes the same read prompt when the new destination has no matching approval. Saved ranges for different destinations cannot combine to cover a read.
- **#27** When ranges 1–40 and 30–50 authorize a read of 20–45, its Console row shows Saved approval used, and its details show the requested 20–45, both contributing ranges, the destination without credentials, and a working Manage approvals link. A read authorized by Allow once or the whole-tool Allow setting has no Saved approval used label.

## Lifetime, revocation and workspace changes

### Combining and revoking approvals

For the same file and permission scope, a request is covered when every requested line is in at least one current remembered range. Remembering 1–40 and then 30–50 covers a read of 20–45. Each approval keeps its original range in Settings and can be revoked separately. Choosing **Allow once** for 30–50 authorizes only that call. The next read still uses the saved coverage of 1–40.

Choosing **Remove** immediately deletes the selected active or paused approval from the approval store and Settings. Keep no revoked approval record. Only timed approvals that reach their deadline appear in **Expired**.

When another active approval still covers part or all of the removed range, show the remaining coverage for the same file and permission scope in Settings. For example, after removing 1–40 while 30–60 remains, show “Lines 30–60 remain approved, including lines 30–40.” Link **Review overlapping approvals** to the remaining approvals that overlap the removed range. Keep **Remove all for this file** separate from individual removal.

**Remove all for this file** covers every active or paused approval for that path in the selected workspace and folder binding, across all permission profiles and destinations. Include both session and persistent approvals. Before removing anything, show the workspace, bound folder, file path and each affected range, profile and destination (provider and endpoint without credentials). Require confirmation. Leave approvals in other workspaces or bindings untouched, even if they point to the same file.

Removing a saved approval affects future reads. Existing history and summaries can still be used at their original approved destination. Sending that history elsewhere still requires the one-time confirmation for a manual destination switch. In Settings, explain the effect beside **Remove** with “Removing this approval affects future reads. Existing chat history and summaries keep their original destination restrictions.”

### Saved approval lifetime

For each **Remember this read** decision, offer **This session**, **7 days**, **30 days** and **Until revoked**, with **30 days** preselected. Show the expiration date for a timed approval on the card and in Settings. For the other choices, show the selected lifetime in both places.

Each timed approval expires 7 or 30 days after the user grants it. Using the approval never moves that deadline, including when a helper uses it or several ranges jointly cover a read. Each approval expires independently. Only current approvals contribute to line coverage. Expiration affects future reads and leaves the destination restrictions on existing content intact.

**This session** lasts until the current Chatbook instance exits. Keep the approval in memory only and exclude it from backups. Changing tabs, ending a run, closing a conversation or switching workspaces does not clear it. New conversations and helpers can reuse it only when the original workspace, bound folder, profile, destination and all other read checks match. Exiting, crashing or restarting Chatbook ends the session.

### Expired approvals in Settings

Move expired timed approvals to a collapsed **Expired** section in Settings → Tools & MCP. Show each approval’s original scope and expiration date for 30 days after it expires, then remove the entry automatically. **Clear expired** removes these entries immediately without affecting active or paused approvals. Expired entries cannot authorize reads or be reactivated, including after backup restore. Under **Ask**, a read that depended on expired coverage requires fresh approval.

### Pausing saved approvals

When the effective `fs_read` permission is **Off**, Chatbook blocks the read and keeps the saved approvals visible and individually revocable in Settings. Label them “Paused while fs_read is Off.” When the permission returns to **Ask**, Settings explains that the remaining saved ranges apply again, subject to the current access checks and any requirement to confirm each call.

### Removing a folder binding

Before the user removes a folder binding, show how many active and paused approvals will be deleted. Confirming removal deletes all session and persistent approvals for that binding across profiles and destinations. Cancelling preserves the binding and its approvals. Adding the same folder again requires fresh approval under **Ask**.

If a bound folder is temporarily unavailable, pause its approvals and keep them visible and revocable. When the original binding and folder identity can be verified again, only still-valid approvals that pass all other checks become eligible. Restored approvals awaiting review stay paused.

### Excluding a file or directory

Before adding an exclusion, show how many active and paused read approvals it will revoke. Confirming deletes all matching session and persistent approvals across profiles and destinations in that workspace binding. A file exclusion covers the exact path. A directory exclusion covers every file beneath it. Cancelling leaves the exclusion list and approvals unchanged.

Removing the exclusion never restores those approvals. Existing runs retain their exclusions under ADR-174. In a new run, once no exclusion still covers the path, the next otherwise eligible read under **Ask** requires fresh approval.

If a new exclusion covers a read awaiting approval, immediately expire the affected decision and refuse that read. Show a quiet Console notice to the user, “Read cancelled because file access changed.” Keep the agent-facing refusal consistent with ADR-174. A late response cannot run the read or save an approval. Removing the exclusion never reactivates the old card.

### Switching permission profiles

Each saved approval stays with the permission profile under which it was granted. When the workspace switches profiles, the newly selected profile evaluates reads under its own policy and saved approvals. Returning to the original profile makes its still-valid, non-revoked ranges eligible again for the same workspace and bound folder, subject to current access checks and confirmation requirements.

### Examples

- **#4** Settings → Tools & MCP shows each saved approval’s original scope and permits individual removal. Removing the 30–50 approval while keeping 1–40 makes 20–45 prompt again under Ask, while 30–40 stays covered. Other providers and ineligible rows offer only decisions they can honor.
- **#10** With ranges 1–40 and 60–70 saved, setting fs_read to Off blocks matching calls and Settings lists both ranges as paused with working Remove actions. After removing 60–70 and switching back to Ask, Settings explains that saved ranges apply again. An eligible read of 12–18 proceeds and a read of 60–70 prompts again.
- **#11** With lines 1–40 saved under Research, switching the workspace to Review with Ask in effect and no matching approval makes a read of lines 12–18 prompt. Returning to Research restores coverage from the original approval if the workspace, binding and other access checks still match.
- **#18** Settings explains that removal affects future reads and that existing history and summaries keep their destination restrictions. After removal, a read that depended on the removed range prompts under Ask. Existing history and summaries remain eligible at their original destination and still require confirmation on a manual send to a different destination.
- **#58** Remember this read offers This session, 7 days, 30 days and Until revoked with 30 days preselected. The card and Settings show the same expiration date for a timed approval or the selected lifetime for the other choices.
- **#59** With lines 1–40 approved for 7 days and 30–50 for 30 days, a read of 20–45 initially succeeds under Ask. Once the first approval expires, 20–45 prompts again while 30–45 remains covered. Existing replies and summaries retain their destination restrictions.
- **#60** With only a This session approval under Ask, a matching read still succeeds in a new conversation after closing the original, switching tabs and returning from another workspace. The other workspace cannot use it. The grant stays in memory only and is absent from backups. After exit or crash, relaunching Chatbook and restoring a backup cannot recover the grant, and the next matching read prompts.
- **#61** A 30-day approval used on day 29 keeps its original expiration date in Settings. At the original deadline, a matching read under Ask prompts again if no other current approval covers it. The same fixed deadline rule applies to a 7-day approval.
- **#62** A timed approval moves to the initially collapsed Expired section at its deadline. Expanding it shows the original scope and expiration date. The entry cannot be reactivated, even after restoring a backup. It disappears 30 days after expiration or immediately on Clear expired. Active and paused approvals remain unchanged.
- **#63** Removing an active or paused approval immediately deletes its record. It appears in neither Expired nor a revocation history, including after restart or after its former expiration date. Other approvals remain intact.
- **#64** With 1–40 and 30–60 approved in the same scope, removing 1–40 immediately shows that 30–60 remains approved, including the overlap at 30–40. Review overlapping approvals opens the remaining 30–60 approval. Paused, expired and other-scope approvals do not count toward active coverage. Remove all for this file is a separate action.
- **#65** For one file with approvals across two profiles and two destinations, Remove all for this file shows the workspace, binding, path and all affected ranges, profiles and destinations before confirmation. Cancelling changes nothing. Confirming removes all matching active and paused approvals, including session approvals. Approvals for another file, another binding or another workspace remain intact.
- **#66** Removing a binding with one active session approval and one paused persistent approval warns that two approvals will be deleted. Cancelling preserves both. Confirming deletes both and leaves other bindings untouched. After adding the same folder again, the next matching read under Ask prompts.
- **#67** A temporarily disconnected folder keeps its approvals paused and revocable. Reconnecting the verified original folder restores eligible coverage without reviving revoked, expired or pending-review approvals. A different folder at the same path cannot use the saved approvals.
- **#68** Excluding docs/setup.md revokes only its approvals in the selected binding. Excluding docs/ with one active approval for docs/setup.md and one paused approval for docs/guides/start.md warns that two approvals will be revoked. Cancelling preserves both. Confirming removes both and leaves docs-old/ and other bindings untouched.
- **#69** After a directory exclusion is removed, a run that already enforced it continues to block reads there. In a new run, a file still covered by another exclusion stays blocked. An otherwise eligible read of a formerly approved file with no remaining exclusions prompts under Ask.
- **#70** While a read approval card is pending, exclude the file or a parent directory. The card expires immediately without waiting for a response, Console explains the access change and the read is refused. Removing the exclusion leaves the card expired. Late Allow once and Remember this read responses neither read the file nor create a saved approval.

## Batch decisions and declined reads

### Approvals on a batch card

Offer **Remember this read** on individual reads when each has its own decision and the card shows its complete path within the identified bound folder and its requested line range. A user can remember one read and allow another once on the same card. **Allow all once** applies to the pending calls for that batch and saves zero approvals.

If a new exclusion covers some pending reads in a batch, immediately expire and refuse only those reads. Discard their unsubmitted selections. Keep the other reads pending on the same card with their selections intact. Update the pending count and the count shown on **Allow all once** to include only eligible reads. Removing the exclusion cannot return an expired read to the batch.

Once a batch card is shown for review, queue any newly requested reads that need approval on a separate card. New requests from the main agent or helpers cannot join the displayed batch, change its count or disturb its selections. **Allow all once** covers only the still-eligible requests originally shown on that card.

After **Remember this read** saves an approval, recheck queued reads against current saved coverage, scope, access checks and the requesting agent’s own policy. Automatically resolve each fully covered, eligible read and show **Saved approval used** on its Console row. Requests that still need confirmation remain pending. Blocked requests stay blocked. Neither **Allow once** nor **Allow all once** authorizes a separate queued request.

### Identical helper reads in a batch

Within one batch, group identical helper reads into an expandable entry only when the path, range, workspace, binding, permission profile, destination and effective permission requirements match. Show the request count and list each helper on expansion. Let the user approve or decline each request independently or choose a counted action such as **Allow all three once**. That action authorizes only the eligible requests in the displayed group and saves no approval. Each request retains its own access checks, execution and Console record. Later arrivals stay in a separate batch.

### Declining a main agent or helper read

An explicit decline blocks only the requesting agent, whether the main agent or a helper, from reading the declined path and line range for the rest of its current run. Apply the decline before rechecking queued requests against any approval saved in the same batch. Refuse matching retries without another prompt, even if saved coverage would otherwise allow them. Other agents keep their own permissions. The block ends with the requesting agent’s run and creates no persistent exception.

If a queued or subsequent request by that agent in the same run includes even one declined line on the same path, refuse the entire request without prompting or returning partial content. This applies to fixed ranges and reads through the end of the file. Separate requests for disjoint ranges follow the usual permission checks.

### Examples

- **#8** On a batch card showing both full paths and ranges, choosing Remember this read for README.md lines 1–40 and Allow once for notes.md lines 1–10 saves only the README.md approval. Under Ask the next notes.md read prompts again. Reads whose full scope cannot be reviewed or whose verdict cannot be set independently have no Remember option. Allow all once saves zero approvals, even after selecting an individual Remember option without submitting it.
- **#71** Exclude one of five pending reads after selecting Remember this read for it and another eligible read. Only the excluded read expires. The other four remain pending with their selections intact, and the card and Allow all once both show four. Choosing Allow all once authorizes only those four reads and saves no approvals. The excluded file stays unread.
- **#72** While five reads are under review, a helper requests three more reads requiring approval. The original card keeps its five requests and selections. The three new requests queue on a separate card, even if one repeats a path and range on the first card. Allow all once on the first card authorizes only its five reads and leaves all three queued requests pending.
- **#73** While lines 1–40 are under review, a matching helper queues reads of 12–18 and 30–50 under Ask. With no other coverage, remembering 1–40 automatically resolves only 12–18 and labels it Saved approval used. The 30–50 read remains pending. If the helper requires confirmation, 12–18 also stays pending. Choosing Allow once for 1–40 leaves both queued reads pending.
- **#74** Three helpers requesting the same read under identical permissions in one batch appear in a single expandable entry listing all three helpers. The user can approve two and decline one independently. Alternatively, Allow all three once authorizes only those three requests and saves no approval. A request for another destination or with different confirmation requirements stays separate. A fourth matching request arriving during review remains queued.
- **#75** In one batch, remember docs/setup.md lines 1–40 for helper A and decline the same read for helper B. B’s queued duplicate and later identical retries in that run are refused without a prompt or a read. Another eligible helper can use the saved approval. In a new run, B can use it if all checks still pass.
- **#76** After declining lines 20–40 for a helper, refuse that helper’s reads of 1–30, 40–50 and 12 through end of file on the same path in the same run. Each refusal returns no content and raises no new prompt, even with saved coverage. Separate reads of 1–19 and 41 through end of file follow normal policy.
- **#77** After declining the main agent’s read of lines 20–40, refuse its queued duplicate and its retry for 1–30 during that run without another prompt or partial content. A helper independently requesting 20–40 remains subject to its own permissions. In a new run, the main agent’s request follows normal policy.

## Conversation history and destination changes

### Automatic fallback after a remembered read

If a run uses a saved read approval and its outgoing history would carry the result to a different fallback provider or endpoint, stop before sending the request. Explain why and offer **Retry at original destination**. The retry targets the same provider and endpoint the read was approved for. If that destination is unavailable, explain that it is unavailable and keep the run stopped.

### Manually sending history to a new destination

When the user manually changes provider or endpoint, a request that would carry history containing a remembered read or a reply based on that read asks for confirmation before sending. Show the provider and endpoint without credentials and label the action “Send this history once.” Explain that it covers only the history in this request. Future requests carrying that history to the new destination need their own confirmation. New file reads follow the new destination’s permission rules.

The user can choose **Send this history once** directly from the card. **Review history** is optional and shows the exact outgoing history prepared for that request. Opening the preview neither sends nor authorizes it.

### Replies inherit destination restrictions

A reply inherits all destination restrictions carried by the history the model actually received when generating it, including previously restricted replies and summaries. This applies even when the reply neither quotes nor summarizes the file. A later send carrying the reply applies its inherited restrictions even if the original read is outside the selected history.

A reply generated from an unforwarded report whose original destination restrictions are missing or damaged inherits that uncertainty. Every later request containing the reply requires fresh one-time confirmation, even at the destination that generated it. Approving one delivery never makes a destination trusted.

### Conversation summaries

When compaction summarizes history containing a remembered read or a reply based on it, send that input only to its approved provider and endpoint. The summary inherits the destination restriction, including when it is compacted again. After a manual destination switch, a request carrying the summary requires **Send this history once** confirmation. **Review history** shows the summary that the request will actually send.

### Compaction with mixed destinations

When history restricted to different destinations still fits in the request, use the existing send confirmation for any history that requires it. If the mixed history needs compaction to fit, pause before sending history to either a summarizer or the model. Explain why and let the user choose which context to carry forward.

Offer **Start context here**. The user selects a turn and can preview the resulting history, which starts at that turn and keeps the turns after it. The selection applies to this send only and leaves the transcript intact. If the retained history still requires destination confirmation, show the existing **Send this history once** card.

### Forking a chat

When Console forks a chat, copied replies keep their destination restrictions. Sending a copied restricted reply to a different destination after a manual switch requires **Send this history once**. New reads follow the fork’s current workspace binding, permission profile, destination and access checks. The fork evaluates any existing saved approval against those current rules.

Keep unforwarded helper reports and their forwarding controls in the original conversation only, even when the report arrived before the fork point. The fork receives the selected transcript with its existing restrictions.

### Quoting with Add to chat

When **Add to chat** inserts a quote from restricted text, the quote keeps its source destination restrictions and shows **Restricted quote** in the draft. Sending it to a different provider or endpoint uses the existing one-time destination confirmation. Removing the quote removes the restriction contributed by that quote. Restrictions from any other retained content still apply.

### More Details

For a restricted selection, **More Details** sends immediately when the side chat’s provider and endpoint match the approved destination. At a different destination, it opens the side chat locally, shows the provider and endpoint without credentials and the exact prepared prompt, and waits for one-time confirmation. The confirmation applies only to that prompt and destination.

### Examples

- **#14** After a saved approval supplies a read result to a run, simulate an error that would normally fall back to another provider or endpoint. The run stops before any request carrying that history reaches the fallback destination. The Console explains why it stopped and offers Retry at original destination. A retry uses that destination or reports that it is unavailable.
- **#15** After a manual destination change, sending history containing a remembered read or a reply based on it shows the destination and requires confirmation before any request carrying that history is sent. Declining leaves it unsent. Confirming releases only the reviewed history in that request to the displayed destination. A different payload, destination or subsequent request needs its own authorization, and a new file read still follows the destination’s effective permission rules.
- **#16** The user can confirm from the card without opening the preview. Review history shows the same history the pending request would send and makes no provider call. Returning from the preview leaves the confirmation pending.
- **#17** Compaction of history containing a remembered read or a reply based on it runs at the approved destination. After replacing the original history with its summary, a send to a manually selected different destination prompts before sending, and Review history shows the exact outgoing summary. Recompacting that summary preserves the same restriction.
- **#19** A request with history restricted to two different destinations uses the existing one-time send confirmation when it fits. If it needs compaction to fit, the Console pauses before sending any of that history to a provider and lets the user choose context to carry forward.
- **#20** On that pause, Start context here lets the user select a turn and preview it and all later turns on the active branch for the pending send. Earlier turns and summaries of the omitted history are excluded from that request. The transcript remains intact, the next send uses its normal history, and the retained context still goes through destination confirmation when required.
- **#21** A reply generated from history containing a remembered read retains the read’s destination restriction even when the reply contains no quote or summary of the file. After Start context here omits the original read and keeps the reply, a manual send of that reply to a different destination still requires confirmation. A reply generated from history with no destination restrictions inherits none.
- **#28** Forking through a restricted reply copies the reply and preserves its destination restrictions. After changing destinations in the fork, sending the copied reply requires confirmation. A new read follows the fork’s current policy and can reuse a saved approval only when the fork meets all of its matching conditions.
- **#29** Add to chat labels an inserted restricted quote in the draft. Sending that draft to a different destination requires the existing one-time confirmation, even if the source reply is outside the selected history. Removing the quote clears its label and its contribution to the destination check. Another restricted quote or retained reply still requires its own applicable confirmation.
- **#30** More Details on restricted text sends immediately to its approved destination. With a different provider or endpoint selected for the side chat, it shows the resolved destination and the exact prompt, including the selection and template text, before any send. Confirming sends that prompt once to the displayed destination. Declining sends nothing, and changing the prompt or destination requires a fresh decision.
- **#85** Fork a conversation after an unforwarded helper report and a restricted reply. The fork contains the reply with its original restrictions and no copy of the report or its forwarding controls. The original conversation still shows the report as Not forwarded and permits local review.

## Helper assignments and reports

### Sending a restricted assignment or follow-up to a helper

When an assignment or follow-up carries a destination restriction and the helper uses a different destination, hold the message in Console before delivery. Show the helper’s provider and endpoint without credentials and offer a local preview of the exact message. The user can authorize one delivery of that message to the displayed destination. The message keeps its inherited restrictions after delivery.

Pause the main agent at the delegation step while the decision is pending. Helpers already running can continue their work. Approval sends the reviewed message and resumes the main agent with the normal delegation result. Declining tells the main agent the assignment or follow-up was declined and lets it continue without that delegation.

### Pending delegation decisions

A pending delegation decision belongs to its live run. Switching tabs keeps the decision pending while that run is still live. Stopping the run or restarting Chatbook expires the decision without delivering the message. A retry requires a fresh decision for the exact message and destination.

If a live helper finishes while a follow-up is awaiting approval, expire the live-helper card and explain that the helper finished. Retrying an eligible continuation shows a fresh card for the new run, with its resolved provider and endpoint, the follow-up and the exact history the new run would receive.

### Forwarding a restricted helper report

When a helper report carries a destination restriction and the main agent uses a different destination, hold the report in Console. A status message can tell the main agent the report is held without including any report content. Show the main agent’s provider and endpoint without credentials and offer **Preview report** and **Forward report once**. The preview shows the exact report that would be forwarded. The approval covers one delivery of that report to the displayed destination. The report keeps its inherited restrictions for subsequent sends.

Also hold a helper report whenever the context the helper actually received to generate it includes lines the main agent was denied in its current run, even at the same destination. This includes replies and summaries that inherited those restrictions. The rule applies even if the report appears unrelated and contains no quotation or paraphrase. Explain the overlap to the user with the file path and affected lines. Offer the same **Preview report** and **Forward report once** actions. Declining sends no report content. Forwarding once leaves the main agent’s read block and all destination restrictions intact.

When both reasons apply, show one Console card explaining the overlap with the declined read and the change of destination. Show the file path, overlapping lines and the main agent’s provider and endpoint without credentials. Offer **Preview report** and a single **Forward report once** action for that exact report and destination. A changed report or destination requires fresh confirmation.

While an incoming helper report awaits confirmation, the main agent continues independent work. Only steps that need the report wait. The main agent may receive a pending status without any report content. After the user approves and the report is delivered, those steps can resume.

If the main run finishes while a report is awaiting confirmation, expire the forwarding card and keep the report available for local review in Console with its restrictions intact. A late response cannot deliver the report or start another run. Forwarding it to a new run requires fresh one-time confirmation for the exact report and that run’s destination, even if the destination is unchanged.

### Retaining unforwarded reports

Keep unforwarded helper reports locally alongside the transcript until the conversation is permanently deleted or the user chooses **Delete report**. Show **Not forwarded** and preserve each report’s restrictions across restarts. Keep the report body out of automatic model context, including history, summaries and retrieval. Local review never authorizes forwarding.

Moving a conversation to Trash retains its unforwarded reports with it. Restoring the conversation restores those reports for local review with their original restrictions and **Not forwarded** labels. Restoration grants no forwarding permission and never revives an expired card. Permanently deleting the conversation also permanently removes its retained reports.

### Examples

- **#22** A restricted helper report is held in Console before it reaches a main agent at a different destination. The card shows the main agent’s provider and endpoint without credentials and lets the user preview the exact report locally before approving. Forward report once delivers that report only to the reviewed destination. A changed report, changed destination or subsequent send cannot use that confirmation. The report’s destination restrictions persist.
- **#23** A restricted initial assignment and a restricted follow-up to a running helper are each held in Console when the helper’s destination differs. The card shows the helper’s provider and endpoint without credentials and offers an exact local message preview. The helper receives the message only after one-time approval for that exact message and destination. A change to either requires a fresh decision, and the message retains its restrictions for future sends.
- **#24** While one restricted delegation awaits a decision, the main agent waits at that step and an already-running helper can continue. Approval delivers the reviewed message and resumes the main agent. Declining delivers no message, reports the refusal to the main agent, and lets it continue on its own.
- **#25** Switching away from and back to the tab preserves the same pending decision while the run is live. Stopping the run or restarting Chatbook while a decision is pending expires it and sends nothing. Retrying shows a fresh confirmation with the message and resolved destination. A late response to the expired card cannot authorize delivery.
- **#26** If a helper finishes while its follow-up is pending, Console explains why the card expired. Approving the expired card neither delivers the message nor starts a new run. Retrying an eligible continuation shows a fresh confirmation with the resolved destination, follow-up and exact outgoing history. The new run receives them only after that fresh approval.
- **#78** After declining the main agent’s read of lines 20–40, let a helper independently read 30–50 at the same destination and summarize lines 30–40. Console holds the report, identifies the path and overlap at 30–40 and offers an exact local preview before delivery. Declining sends no report content. Forward report once delivers only that report once, and a direct retry of 20–40 by the main agent remains blocked for the run.
- **#79** With lines 20–40 declined for the main agent, hold a helper report saying only “All checks passed” if its generation context included lines 30–50 of that file or a reply or summary derived from those lines. The same report generated without overlapping content or its derivatives follows the ordinary forwarding rules.
- **#80** A report that overlaps a declined read and would cross destinations triggers one card showing both reasons, the affected path and lines, the destination and an exact preview option. One confirmation forwards the reviewed report once to the displayed destination without a second prompt. Declining sends nothing. Neither decision changes the read block or the report’s destination restrictions.
- **#81** With a helper report held in Console, the main agent can complete an independent step while a step that needs the report waits. Before approval, the main agent receives no report content, even when the user opens Preview report. After Forward report once delivers the report, the dependent step can resume.
- **#82** Finish the main run with a report awaiting approval. The card expires and the report remains locally viewable. A late approval sends nothing and starts no run. A new run receives no report content until the user confirms forwarding on a fresh card showing the new run’s destination and offering the exact report preview.
- **#83** After restarting Chatbook and reopening the conversation, an unforwarded report remains locally reviewable with its Not forwarded label and original restrictions. Previewing it and continuing the conversation leaves its contents out of automatic history, summaries and retrieval. Delete report removes that report without changing the rest of the transcript.
- **#84** Move a conversation containing an unforwarded report to Trash and restore it. The report remains locally reviewable with its original restrictions and Not forwarded label. It stays out of automatic model context, and forwarding requires fresh confirmation. An expired card stays expired. Permanently deleting the conversation removes its retained reports as well.

## Notes, search and sync

### Saving a restricted excerpt as a note

**Create Note** saves the excerpt locally right away and preserves its source destination restrictions. Including that excerpt in a request to a different provider or endpoint requires one-time confirmation for the exact outgoing content and destination.

A note containing a restricted excerpt stays on the device. Show **Device only** in the note’s details and exclude the note from server sync.

Ordinary edits preserve the note’s **Device only** status and destination restrictions, even if the user deletes or replaces the original excerpt.

### Automatic Library retrieval

When automatic Library retrieval finds an excerpt whose restriction does not cover the outgoing provider and endpoint, leave the excerpt out and let the automatic send proceed. Show a quiet **Review and include** action. The user can preview the excerpt, see the destination and approve including it once in a request to that destination.

### Local indexing for restricted excerpts

Keep restricted excerpts searchable with on-device keyword indexing or on-device embeddings. When the configured embedding backend is hosted, keep restricted text out of embedding requests and leave it available to local keyword search. Apply the same rule to indexing, reindexing and backfill.

### Manually exporting a Device only note

Allow explicit export of a **Device only** note after confirmation. Show the destination file path and explain that the exported copy is outside Chatbook’s controls. Confirmation applies to that export at the displayed path. The Library note retains its restrictions. Confirmed file export is the supported way to make an external copy. Omit a **Create unrestricted copy** action in Library.

### Reimporting exported notes

A Markdown export carries the note’s **Device only** status and the original destination restrictions. Reimporting the Markdown with that metadata intact restores both. Plain-text files and Markdown files without the metadata use the ordinary import flow.

### Examples

- **#31** Create Note saves a restricted selection locally without a provider request or a send confirmation. Reopening the note retains the excerpt’s restriction. Staging the excerpt in a request to a different destination requires one-time confirmation showing the outgoing content and destination. Saving the note itself authorizes no such send.
- **#32** If automatic Library retrieval finds an excerpt restricted to a different destination, the outgoing request omits it and proceeds with eligible matches. Review and include shows the exact excerpt and destination before a one-time send, including when the original request has already gone out. Declining leaves the excerpt out, and the decision applies only to the reviewed excerpt and destination for that request.
- **#33** A note containing a restricted excerpt is discoverable by local keyword search even when hosted embeddings are configured. Initial indexing, reindexing and backfill send no restricted excerpt or excerpt-derived title to a hosted embedding service. With an on-device embedding backend, restricted excerpts can also be indexed for semantic search.
- **#34** A note saved from a restricted excerpt shows Device only in its details and remains available in the local Library. With server sync enabled, automatic and manually triggered sync omit the restricted note, including its title and body.
- **#35** Exporting a Device only note as Markdown or plain text shows the destination file path and explains that the exported copy is outside Chatbook’s controls before writing. Confirming writes to the reviewed path, while declining leaves it untouched. Changing the path requires a fresh confirmation. The original note remains Device only.
- **#36** Exporting a restricted note as Markdown and reimporting it with intact restriction metadata restores Device only and the original provider and endpoint restrictions. The imported note stays out of server sync and sending the excerpt to another destination requires one-time confirmation. A plain-text export and a Markdown copy without the restriction metadata follow the ordinary import flow.
- **#37** After deleting the original excerpt from a restricted note and saving, the note still shows Device only and server sync omits it. Sending the remaining note content to a different provider or endpoint still requires one-time confirmation.
- **#38** For a Device only note, Library offers the confirmed file export flow and no action to make an unrestricted Library copy. Export leaves the source note Device only.

## Export and reimport

### Exporting conversations and shareable chatbooks

Before exporting a conversation or shareable chatbook containing destination-restricted content, identify the restricted items, show the destination file path and warn that the exported copy is outside Chatbook’s controls. Require confirmation for this selection and path before writing. The original items keep their restrictions.

Exclude unforwarded helper reports by default from conversation exports and shareable chatbooks. List available reports as **Not forwarded** with each initially unselected. Let the user select individual reports for this export. Include only explicitly selected reports after the user confirms the selection and file path with the existing export warning. Exporting a report leaves its local status and restrictions intact and grants no forwarding permission.

Where the format supports restriction metadata, preserve each item’s original destination restrictions and any **Device only** status. Restore them on reimport when the metadata is intact.

When an exported helper report has intact metadata identifying it as unforwarded and preserving its restrictions, restore it alongside the imported conversation as **Not forwarded**. Allow local review and keep the report out of automatic model context. Forwarding requires fresh one-time confirmation for the exact report and receiving destination, even at the original destination.

If the report is identifiable as unforwarded but its destination restrictions are missing or damaged, import it for local review as **Not forwarded**. Explain that Chatbook could not verify the original restrictions. Keep it out of automatic model context and treat no destination as preapproved. Each delivery requires explicit one-time confirmation for the exact report and displayed destination.

### Examples

- **#43** For both a restricted conversation export and a shareable chatbook containing restricted and unrestricted items, review identifies the restricted items, shows the output file path and warns that the copy is outside Chatbook’s controls. Declining leaves the destination untouched. Changing the path or selection requires fresh confirmation. Confirming writes the reviewed export and leaves the original restrictions intact.
- **#44** For each supported format that carries restriction metadata, reimporting an exported conversation or shareable chatbook with intact metadata restores each item’s original provider and endpoint restrictions, including inherited restrictions, and preserves Device only status on restricted notes. Unrestricted items in the same package remain unrestricted.
- **#86** For both conversation exports and shareable chatbooks, two unforwarded reports appear unselected and the default export contains neither. Selecting one and confirming the export includes only that report. Declining writes nothing. Both originals remain Not forwarded with their restrictions intact, and a new export starts with both unselected.
- **#87** Reimport a chatbook containing an explicitly exported unforwarded report with intact metadata. The report appears as Not forwarded with its original restrictions. Previewing it locally and continuing the conversation leave its contents out of automatic history, summaries and retrieval. Forwarding to the original destination still requires fresh confirmation, and declining sends nothing.
- **#88** Import two identifiable unforwarded reports, one with missing destination metadata and one with damaged metadata. Both remain locally reviewable with a warning and neither enters automatic history, summaries or retrieval. Declining forwarding sends nothing. Approving one delivery grants no permission for a later delivery, even to the same destination. If the recipient generates a reply from the report, sending that reply again requires fresh confirmation at every destination, including the one that generated it.

## Import conflicts and recovery

### Reviewing import conflicts

When an imported note or conversation conflicts with an existing item and either side has restrictions, require explicit review before resolving the conflict. Show the existing and incoming restrictions side by side, including **Device only** where applicable. Make it clear when one side has no restrictions. Preselect **Keep both** and wait for confirmation.

**Keep both** leaves the original untouched and imports a separate copy with its own restrictions. **Replace with combined restrictions** uses the incoming content and retains every restriction from both sides, including **Device only** if either note had it. **Skip** leaves the existing item unchanged and imports no copy.

For multiple conflicts, list every affected note and conversation with both sets of restrictions. Let the user apply **Keep both** or **Skip** in bulk and override individual choices before confirming. Require separate confirmation for each **Replace with combined restrictions** decision. A batch confirmation cannot authorize a replacement.

If either item in a reviewed conflict changes before the decision is applied, invalidate only that conflict’s decision. Highlight what changed, show the current restrictions on both sides and require a fresh decision before acting on that item. Keep the decisions and individual replacement confirmations for unchanged conflicts.

Pause the entire import while any changed conflict awaits review. Make no further writes, including for unaffected items. Resume only once all outstanding conflicts have been resolved, using the preserved decisions for unchanged items.

### Staging and cancelling imports

Stage all additions and replacements until the entire import succeeds. During processing and conflict review, the Library continues to show existing versions. Users can review incoming changes in the import wizard. The imported versions become visible and editable in the Library together only when the whole batch succeeds, with their relationships and restrictions in place.

Cancelling a paused import stops pending work and rolls back the entire import by discarding the staged changes. Preserve existing content, relationships, destination restrictions, **Device only** status and unrelated edits made while the import was running or paused.

### Recovering an interrupted import

After a crash or restart, keep persistently staged progress and review decisions protected on the device. Offer **Resume** and **Discard** before continuing. Leave the Library unchanged while the decision is pending.

**Resume** revalidates previous decisions before continuing from saved progress. Retain decisions that still match, highlight changed conflicts and pause the batch for fresh review of only those conflicts. **Discard** clears the staged import and its saved decisions without changing the Library.

When staging is complete and the staged copy passes verification, **Resume** uses that copy even if the source archive moved, changed or was deleted. If staging was incomplete, require the original archive to finish staging. Let the user locate it if it moved and verify that its contents match the original before resuming. A different archive cannot inherit the saved decisions.

### Protecting staged imports

For an import containing destination-restricted content, automatically encrypt staged data and saved review decisions before writing them to disk. Protect the device-bound key in secure local key storage. When the key is available, **Resume** requires no separate import passphrase. If secure key storage is unavailable, explain why persistent staging is unavailable and never write a plaintext recovery copy.

For a new restricted import when secure key storage is unavailable, offer **Import in memory** if the selected content can be processed safely in memory. Explain before the user chooses that a crash or restart loses progress. Also offer **Retry secure storage** and **Cancel**. In memory-only mode, keep previews, extracted content and review decisions in memory until the batch succeeds or is discarded. Never spill to temporary files. If the batch exceeds the safe memory limit, require secure storage to proceed and leave the Library unchanged.

### Interrupted import retention

Keep an interrupted import with persistent staging available for recovery for seven days. Before expiration, warn the user when the staged data and saved review decisions will be discarded and offer **Extend retention**. Show the updated deadline after an extension. If the recovery period expires without an extension or resumption, discard the staged data and saved decisions. Leave the Library and source archive untouched.

If secure key storage is temporarily locked, keep the encrypted import pending and show its current expiration deadline. Offer **Retry**, **Remind me later** and **Discard**. **Retry** checks key access again and returns to the normal recovery choices when access is restored. **Remind me later** dismisses the prompt while keeping recovery pending. Neither action changes the deadline. **Discard** removes the staged import and saved decisions without requiring an unlock.

### Examples

- **#45** For both notes and conversations, a conflict involving a restricted item requires explicit review even when a general import strategy is selected. Review shows both sets of restrictions, including when only one side is restricted. Keep both is preselected. No conflict is resolved by the preselection alone.
- **#46** For both item types, confirming Keep both preserves the original and creates a separate item with the incoming restrictions. Replace with combined restrictions uses the incoming content and preserves all restrictions from both sides, including Device only on either note. Skip leaves the original untouched and creates no copy.
- **#47** In a batch of restricted note and conversation conflicts, review lists both sets of restrictions for every item. The user can select Keep both or Skip in bulk and override individual rows. If two rows are marked for replacement, confirming one authorizes only that replacement. Neither bulk actions nor batch confirmation can authorize the other.
- **#48** After the user confirms replacement of a note and a conversation, change the note’s content or restrictions before import applies the decision. The note remains untouched until the user reviews the highlighted change and confirms a fresh choice. The conversation’s confirmation remains valid. The same behavior applies when only the conversation changes.
- **#49** If two reviewed conflicts change before the first import write, the entire batch stays paused, including an unrelated new item. Resolving just one conflict causes no writes. After both are resolved, the import resumes without asking again about unchanged items. If a change is detected mid-import, no remaining items are written while review is pending.
- **#50** Cancel a paused import after staging a new conversation and a replacement for a Device only note. Neither staged change ever appears in the Library. The original note retains its content, links, Device only status and destination restrictions. An unrelated edit made during the pause remains intact.
- **#51** While a batch is processing or paused, the import wizard can show incoming changes for review. The Library shows the original note and offers no way to open or edit either staged version. On success, the new conversation and replacement note become visible and editable together with their reviewed restrictions and links. A failed batch publishes neither change.
- **#52** Interrupt a staged import after two replacement confirmations. On restart, Chatbook offers Resume and Discard without automatically continuing or publishing changes. If one item changed, Resume preserves the other confirmation and waits for fresh review of the changed conflict. Completing the batch publishes each item once with its restrictions intact. Discard instead removes the saved progress and decisions, leaves the Library unchanged and prevents a recovery prompt for that import on the next restart.
- **#53** With a complete verified staged copy, Resume imports the reviewed content after the original archive is moved, deleted or replaced, without requiring the source again. With incomplete staging, a matching archive at a new path allows recovery. A missing or mismatched archive leaves recovery paused and the Library unchanged, even if the replacement has the original filename.
- **#54** An interrupted import has a seven-day recovery period. Before expiration, the warning shows the deadline and offers Extend retention. Extending shows a later deadline and keeps recovery available past the original deadline. Without extension or resumption, expiration clears staged data and saved decisions and removes the Resume option without changing the Library or source archive.
- **#55** A mixed import containing a restricted note persists its staged data and review decisions only in encrypted form. After a restart on the same device with the key available, Resume requires no additional import passphrase. Copying the staged files alone to another device does not enable recovery. With secure key storage unavailable, Chatbook explains the limitation and writes no persistent staging data or review decisions for a new restricted import.
- **#56** With secure key storage unavailable, a small restricted import offers Import in memory, Retry secure storage and Cancel. The user sees the loss-of-progress warning before choosing memory-only staging. Preview, extraction and conflict review create no staging or recovery files. Restarting before completion leaves the Library unchanged and offers no recovery. If the batch exceeds the safe memory limit, Chatbook requires secure storage to continue and never falls back to disk staging in plaintext.
- **#57** With key storage locked, an interrupted encrypted import remains pending. Retry and Remind me later preserve the same expiration deadline. After unlocking, Retry offers Resume without starting the import automatically. If storage stays locked, Discard or expiration clears recovery data without changing the Library or source archive.

## Backups and restored permissions

### Encrypted backup and restore

Include **Device only** notes and their destination restrictions in encrypted backups that cover Library notes. Show their inclusion in the backup review. On restore, retain **Device only** status and the original destination restrictions.

Require encryption for the entire backup whenever it includes any destination-restricted content, including read results, replies, summaries and **Device only** notes. If encryption is off, pause in backup review and explain “This backup includes content with destination restrictions. Encrypt the backup to protect that content outside Chatbook.” Offer **Enable encryption** and keep the selection intact. If the user declines or encryption fails, create no archive. Never silently omit restricted content.

Restore each item with all its original provider and endpoint restrictions, including restrictions inherited from multiple sources. These restrictions apply immediately, even while restored read approvals are paused for review.

### Restoring saved read approvals

Restore unexpired persistent read approvals as **Paused for review**. Show the workspace, bound folder, permission profile, file path, line range and destination (provider and endpoint without credentials) for each approval. The user must explicitly reactivate a reviewed approval before it can cover a read. Switching profiles or returning from **Off** to **Ask** leaves this review pending.

If Chatbook cannot verify the original folder binding, disable reactivation and explain why. A matching path alone is insufficient. The next otherwise eligible read under **Ask** requires fresh approval. Current access checks still apply.

### Examples

- **#39** Review for an encrypted backup covering Library notes shows that Device only notes are included. After restoring that backup, those notes retain their content, Device only status and original provider and endpoint restrictions. They stay out of server sync and still require one-time confirmation for a send to a different destination.
- **#40** A restored approval shows Paused for review with its workspace, bound folder, permission profile, path, range, provider and endpoint without credentials. Returning to the original profile or switching Off back to Ask cannot reactivate it. With the original binding verified, an eligible matching read under Ask prompts before explicit reactivation and uses saved coverage afterward. If the binding is missing, changed or unverifiable, reactivation is unavailable and the next otherwise eligible read under Ask prompts even at the same path.
- **#41** With encryption off, a backup containing any destination-restricted content triggers an explanation and an Enable encryption action before continuing. This applies both to Device only notes and to a backup containing only a restricted conversation. Enabling encryption retains the full selection. Declining or failing to encrypt produces no archive. This rule adds no encryption requirement when the selection contains no restricted content.
- **#42** After an encrypted backup is restored, each restricted item retains all its original provider and endpoint restrictions. A restored reply that inherited restrictions from two destinations retains both, even while saved read approvals are paused. Manually sending it to a third destination still requires one-time confirmation. Unrestricted items in the same archive remain unrestricted.

## Related references

- [mcp-hub.md](../../Docs/Architecture/mcp-hub.md)
- [console-file-authority.md](../../Docs/Architecture/console-file-authority.md)
- [174-workspace-binding-exclusions.md](../../backlog/decisions/174-workspace-binding-exclusions.md)
- [local_tool_provider.py](../../tldw_chatbook/Agents/local_tool_provider.py)
- [300-local-agent-tool-permission-boundary.md](../../backlog/decisions/300-local-agent-tool-permission-boundary.md)
- [110-cross-provider-fallback-and-history-projection.md](../../backlog/decisions/110-cross-provider-fallback-and-history-projection.md)
- [052-console-conversation-memory-and-compaction-policy.md](../../backlog/decisions/052-console-conversation-memory-and-compaction-policy.md)
- [136-scoped-child-progress-and-supervisor-relay.md](../../backlog/decisions/136-scoped-child-progress-and-supervisor-relay.md)
- [334-console-chat-fork-copy-and-authority-boundary.md](../../backlog/decisions/334-console-chat-fork-copy-and-authority-boundary.md)
- [068-console-text-selection-and-annotations.md](../../backlog/decisions/068-console-text-selection-and-annotations.md)
- [rag.md](../../Docs/Architecture/rag.md)
- [073-notes-sync-round-trip-and-interoperability-constraints.md](../../backlog/decisions/073-notes-sync-round-trip-and-interoperability-constraints.md)
- [126-complete-local-backup-and-recovery.md](../../backlog/decisions/126-complete-local-backup-and-recovery.md)
- [Google Antigravity permissions](https://antigravity.google/docs/permissions/)
