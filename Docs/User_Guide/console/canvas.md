# Canvas — create, revise, inspect, and recover interactive artifacts

Canvas is the Console companion for a substantial visual or interactive result:
a chart, calculator, form, diagram, small simulation, or polished single-page
document. Ordinary prose and short code snippets are usually clearer in chat.
Canvas accepts one complete, self-contained HTML document per revision.

When a substantial visual or interaction would materially help, the assistant
should first offer one in a short sentence describing the artifact and its
benefit. It should wait for acceptance before loading detailed guides,
delegating, or generating source. A decline keeps the work in chat without
repeating the same offer; no answer does not count as acceptance. Explicit
Canvas creation requests and requested edits already authorize that work, so
they need no extra offer. Consent covers that artifact and bounded corrections;
unrelated artifacts or unrequested redesigns need a new offer. If the context
no longer establishes consent, the assistant should clarify. These are model
instructions, not a host-enforced approval gate or a token-budget guarantee.

Mermaid code fences offer the same **Open in Canvas** and **Open as new**
actions. The diagram text is escaped into a text-only declaration in a complete
HTML document. HTML fence identities remain stable when Mermaid fences appear
before them. Each diagram must contain nonempty valid Unicode within 8 KiB.
The exact locally qualified `canvas-v2-mermaid-1` subset is enabled as the diagram
profile. There is no environment or archive override. Ordinary Canvas documents
without diagrams continue to use V1. Qualification used local Chromium and does
not claim hosted-CI or cross-engine coverage; see the
[qualification record](../../Canvas/V2_VERIFICATION.md) for exact scope and
limitations.

The initial Mermaid subset covers acyclic TD/TB/LR flowcharts and simple sequence
diagrams with explicit participants, messages and notes. It excludes subgraphs,
cycles, configuration directives, themes, HTML/Markdown labels and upstream
Mermaid browser APIs. The assistant receives bounded guidance for the selected
profile, including complete examples and shared limits. Historical revisions
keep their exact profile, even when the creation default changes.

## Optional `$canvas` skill

Ordinary Canvas use does not require installing a skill. The built-in
`canvas_guide` tool supplies focused product guidance after a request or accepted
offer, loading only the topics needed for the work.

To use the optional explicit shortcut, obtain the repository's
[`Docs/Examples/skills/canvas` directory](../../Examples/skills/canvas/SKILL.md)
and import that folder through **Library > Skills**. Review its content and
approve trust there before invoking it; import alone does not grant trust.
The example is not automatically installed or trusted and should not overwrite
an existing customized skill without your choice.

Use `$canvas Create a savings calculator` or include `$canvas` in a concrete
request. It expands inline in the owning Console conversation, retaining that
run's available tools without starting a child run. Bare `$canvas` asks for
clarification before authoring. Missing, locked, or untrusted invocations follow
normal skill availability and trust handling; a refused invocation must never
be silently replaced with ordinary Canvas work. An embedded blocked mention
stays literal with a notice. Changes to an imported skill require fresh review.

## Create or open a Canvas

Ask the Console assistant to create a Canvas and describe the interaction you
want. In plain chat the assistant has the Canvas tools only with **Full agent
tools** on (**Settings ▸ Tools & MCP ▸ Servers ▸ built-in row ▸ Tool gates**,
off by default), or for one turn that names the imported `$canvas` skill; see
[what plain chat offers](agent-runs-and-tools.md#what-plain-chat-offers--the-light-tool-surface).
A conversation may own multiple named Canvases; the Canvas selector shows
only those reachable from the conversation's active message branch. One Canvas
and revision is selected in each live Chatbook session.

Assistant `html` code blocks also offer **Open in Canvas**. Repeating that action
reopens the same imported Canvas; **Open as new Canvas** deliberately creates a
separate identity. Successful assistant creates open automatically when
**Settings > Privacy & Security > Open Canvas automatically after a successful
create** is enabled. Updates hot-reload an already-open preview but do not force
a closed preview to open.

If Canvas refuses a code block because of compatibility issues, the Console
replaces the composer's draft with an unsent request to rewrite that block, which
names the issues. This works alike in saved and temporary chats. Any other failure to open
a block, or a chat that changed in the meantime, shows a short notice and leaves
the draft alone.

The revision selector and transcript Canvas cards open exact immutable
revisions. **Pin revision** stops following newer changes and starts a fresh
authorized preview, resetting page-local interaction state. **Follow latest**
returns to the branch-resolved head. Choosing an older revision changes the base
for the next edit: that edit creates a new branch instead of rewriting history.

If a card, **Retry opening** or an automatic open cannot open its Canvas, for
example because that Canvas is not on this branch, the Console shows a short
notice and the chat stays as it is. With Canvas turned off, a card and **Retry
opening** show the same kind of notice, and nothing opens automatically.

## Revise, rename, and undo

Tell the assistant to update the Canvas. It reads the selected complete source
and revision ID, then supplies one complete replacement document against that
exact parent. If another edit changed the parent, the update reports a conflict;
ask the assistant to reread and retry rather than overwriting the newer work.

Changing the title in the Canvas toolbar also creates a revision. After an
update, **View previous** opens its parent revision. This is Canvas undo: it
selects the earlier immutable version, and a later edit branches from it. It
does not rewind chat history or delete the newer revision.

Canvas revisions created by an assistant commit atomically with that assistant
turn. Cancelling or failing the turn discards its staged changes and leaves the
last committed preview available. The same holds for a reply that stopped at a
recovery card: what it staged is discarded, and **Retry anyway** or **Retry
response** makes its own revisions.

Source acceptance is independent of preview success. The toolbar distinguishes
**Preview pending**, **Preview ready**, **Preview failed** and **Source only**.
A failed new revision remains saved and identifiable; it does not show an older
diagram as if the new revision had rendered. Inspect its exact source or choose
**View previous** explicitly. Diagram failures show a bounded code, ordinal and
location when available, with a specific repair hint.

**Prepare repair draft** opens the existing confirmation dialog with trusted,
source-free guidance. Only **Send to composer** inserts the unsent draft into the
same unchanged Chatbook composer. Nothing is submitted automatically, and a
browser error never retries a model tool call. A changed conversation or composer
refuses stale insertion.

Source HTML downloads containing Mermaid declarations require their compatible
Chatbook profile to render; they are not standalone rendered diagrams. A
scripts-disabled or unavailable-profile opening shows inert source. Profile
revocation never substitutes another renderer. Packaged runtime updates require
restarting the native host or served parent and all children; browser refresh
does not update the process-owned runtime snapshot.

If a saved profile is revoked or missing, preserve its source or export its
Chatbook archive. Ask explicitly for a **new Canvas** adapted to an allowed
profile (for example V1 HTML without Mermaid); this creates a separate Canvas
and leaves the old source, profile and revision history intact. Updating the old
Canvas is not an implicit profile migration. A newly allowed preview closes the
old source-only dialog and restores normal preview interaction.

## Temporary chats and portable history

A Canvas in a temporary chat carries a **Temporary** badge and remains in
memory. Use the chat's **Save** action to promote the complete message tree and
Canvas graph together. Closing an unsaved temporary chat destroys that staged
Canvas state; closing only the browser preview does not.

Durable Canvas history is included in a Canvas-bearing **Chatbook archive**.
Those archives use format 3.0 and preserve the message tree, Canvas identities,
revision parents, origins, titles, runtime profiles, and inert source files.
Transcript-only exports are not a full Canvas-history backup. Canvas is local to
the Chatbook host and is not included in server synchronization.

Restoring the same identities skips only an exact match, including exported
citation context. Divergent records are rejected without overwrite. Validation
does not provision citation keys or reconcile legacy citation history; if that
history cannot be verified read-only, the restore is refused until the local
citation state is reconciled.

## Source and confirmed actions

The trusted Canvas toolbar offers:

- **Inspect source** for the exact read-only revision source;
- **Copy source** with a warning that running it elsewhere leaves Canvas
  protections;
- **Download** for an inert `canvas-source.canvas.html.txt` source file;
- **Download as runnable HTML**, an explicit confirmed action that produces an
  `.html` file outside Canvas protections.

Generated code cannot perform a host action directly. `canvas.submit(...)`
opens a confirmation showing the complete bounded value; confirmation inserts
an unsent Console draft for review. `canvas.download(...)` shows filename, MIME
type, and size before confirmation starts the trusted browser download. Cancel,
expiry, a changed draft/selection, or a stale capability causes no insertion or
download.

## Compatibility and recovery

Canvas V1 supports inline HTML/CSS and classic scripts through its documented,
bounded DOM, forms, events, styles, passive SVG, timers, JSON, console, submit,
and download facades. It does not support modules, external scripts or URLs,
browser networking, storage, cookies, filesystem access, Chatbook APIs, or the
parent-page DOM. See [Canvas V1 runtime compatibility](../../Canvas/V1_RUNTIME_COMPATIBILITY.md)
for the exact API subset and fixed quotas.

Unsupported content is refused or appears as a bounded **Compatibility note**.
If a generated script fails or exceeds a runtime boundary, Canvas discards that
script worker and keeps the inert document available. Choose **Reopen with
scripts disabled** to inspect the non-scripted document and source. There is no
native-JavaScript fallback. Ask the assistant to adapt the source to Canvas V1,
then create a new complete revision.

## Security boundary and availability

Generated Canvas code has strict zero egress: no network, host filesystem,
cookies or storage, Chatbook API, or parent DOM. The trusted shell, compiler,
renderer, gateway, and user-confirmed submit/download actions are host product
code outside that generated runtime. Canvas is therefore not a general sandbox
for arbitrary code copied from elsewhere, and saving runnable HTML explicitly
leaves its protections.

**Settings > Privacy & Security > Enable Canvas tools, actions, and browser
delivery** is the global kill switch. Turning it off immediately revokes Canvas
execution and browser delivery while preserving stored artifacts. Re-enabling
the saved setting requires restarting Chatbook. On is not enough for plain chat:
the assistant's Canvas tools also need **Full agent tools** (see
[Create or open a Canvas](#create-or-open-a-canvas)).

`TLDW_CANVAS_ENABLED` and `TLDW_CANVAS_AUTO_OPEN_ON_CREATE` override their
saved TOML preferences when non-empty. Values are trimmed and accept only
case-insensitive `true` or `false`; empty values fall back to TOML/defaults, and
malformed values fail closed. An invalid non-table `[canvas]` configuration
cannot be enabled by the environment. Settings displays the effective values,
so saving TOML does not defeat an environment override. After a disable is
accepted, the process latch remains disabled until restart even if an effective
preference later reads true.

For remote browser admission, TLS, and incident response, see the
[Web Server operations guide](../../../tldw_chatbook/Web_Server/README.md).

V2 adds only the documented offline Mermaid subset, not arbitrary browser
libraries. V3 multi-file virtual filesystems and Canvas server synchronization
remain deferred. See [V2 compatibility](../../Canvas/V2_RUNTIME_COMPATIBILITY.md)
for exact diagram limits and [qualification scope](../../Canvas/V2_VERIFICATION.md).
