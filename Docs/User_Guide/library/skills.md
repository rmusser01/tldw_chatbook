# Library Skills — create, import, review, and trust reusable skills

## Skill repositories and framework repositories

Review the detected package shape before importing:

- A root skill has one `SKILL.md` at the selected root.
- A multi-skill repository presents the discovered skill directories as separate candidates.
- A generic framework repository is not silently treated as a Codex skill merely because it contains prompts, agents, or automation files.

Local and cloned content remains untrusted during review. Import is not trust approval, and the UI reports the completed import result—not the result of a second submit that was refused while the first import was running. Wait for the active import to finish before selecting another path.

If a repository is classified as a framework, follow its own installation documentation outside the skill importer or package it deliberately as a compatible skill. Classification alone does not install, execute, or grant permissions to the repository.

## What this screen is for

A skill is a reusable instruction pack — a `SKILL.md` body plus optional
supporting files — that you run in Console by starting a message with
`$name` (see [Agent runs & tools](../console/agent-runs-and-tools.md)).
This Library panel is where skills live: create and edit them, import them
from files, folders, or URLs, and — the part nothing else does — review and
approve them in the trust panel. A skill that isn't trusted refuses to run
in Console, and this is the screen that fixes that.

## Getting there

Press **Ctrl+3** (or **Ctrl+P** → "Tab Navigation: Switch to Library"),
then in the left rail's
**Browse** section click **Skills** (the row shows its count). To start a
new skill, use the rail's **Create ▸ New skill** instead — it opens the
editor in create mode.

## Layout tour

```text
Library rail                 Skills list + selected Skill
┌────────────────────┐       ┌──────────────────────────────────────────┐
│ Browse             │       │ Skills (N)                               │
│   Skills           │  ───▶ │ Filter skills…                           │
│ Create             │       │ sort: Name        Import skill…          │
│   New skill        │       │ ✓ code-review · trusted                  │
└────────────────────┘       │ ⚠ summarize · needs review               │
                             └──────────────────────────────────────────┘
```

The list canvas, top to bottom:

- **Heading** — "Skills (N)".
- **Trust header** — one line stating the current trust posture, with an
  action button when there is something to do (both hidden while the list
  is empty). The lines and their buttons are listed under Features below.
- **Filter** — "Filter skills… (Enter)".
- **Toolbar** — "sort: Name" / "sort: Status" (press to open a one-row
  strip of Name / Status with ✓ on the active one and pick directly;
  Status puts needs-review skills first) and "Import skill…".
- **Rows** — one per skill: **⚠ name** (blocked — needs review before use)
  or **✓ name** (usable), each followed by its trust state in words —
  `· trusted`, `· needs review`, or `· locked` — and a dimmer description
  line underneath. A state the app does not recognise shows the glyph with
  no word, rather than claiming a trust it cannot vouch for. The words are the row's real signal; the glyph repeats
  them for scanning, and the canvas legend defines no trust glyph.
- **Empty state** — "No skills yet — use Create ▸ New skill in the rail,
  or Import skill… above." (a filter with no matches shows "No skills match your
  filter." instead).

Select a row with **Enter** to open **Overview** in the work pane. Choose
**Edit**, **Trust**, or **Files** above it for that part of the Skill. The list
stays mounted beside the work pane. At narrow widths, the vertical **Skills**
grip reveals the list; **Back to list**, **Discard changes**, and new-draft
**Cancel** reveal it and return keyboard focus there. Below 64 columns with no
Skill open, the list takes the whole stage. With a Skill open, the grip gives
the list the whole stage rather than squeezing the work pane beside it, and
the same grip returns to the Skill with focus in it.

## Features & controls

### Trust header (list)

| Line | Action button |
|---|---|
| "Skill trust isn't set up, so every skill you added reads “needs review” — built-in skills don't need it. Set it up to review and use yours." | **Set up skill trust** |
| "Skill trust needs to be set up again after an update." | **Set up skill trust** |
| "Skill trust is temporarily unavailable — try again." | **Retry** |
| "Skill trust is locked for this session." | **Unlock** |
| "Skill trust can't be verified — set it up again." | **Set up skill trust** |
| "N skill needs review before use." / "N skills need review before use." | **Review** (opens the first blocked skill's editor) |
| "Skill trust: ready." | — |

A standalone **Reset skill trust…** button appears next to the header for
the locked and set-up-again states. It two-step confirms with "Reset skill
trust? Every skill will need re-approval. Your skills are not deleted."
(**Reset** / **Cancel**).

### Built-in skills

Some skills ship with the app — today, **Character Creator**
(`character-creator`), which guides the Console assistant through creating
and editing character cards. A built-in row reads **Built-in** after its
trust word and always shows ✓: built-ins are checked against the copy
shipped with the app, so they never need review and work before skill trust
is set up.

Selecting a built-in opens a **read-only preview**, not the editor — the
heading reads "*name* · Built-in (read-only)" above the rendered skill, with
two controls:

- **Customize** copies the skill into your own skills ("Copied to your skills
  — edit your copy."). Your copy then replaces the built-in everywhere (its
  row reads **overrides built-in**) and, like any skill you add, it needs
  review before the assistant can use it once trust is set up. Delete your
  copy to go back to the built-in.
- **Enabled** turns the built-in off or on for the assistant, the `$name`
  command and the Console, without a restart. A disabled built-in stays in
  the list as **Built-in · Disabled** so you can turn it back on. The setting
  is saved as `disabled_builtins` under `[skills]` in `config.toml`.

A built-in can't be edited or deleted in place — Customize is the way to
change one.

### Pager

The pager under the list shows the item range, and — only when a second page
exists — the page number, the boundary reason, and the **Previous** / **Next**
controls. A list that fits on one page has nowhere to page to, so none of that
chrome is drawn; this matches every other Library list.

### Importing

**Import skill…** opens an inline row: an input with placeholder "SKILL.md file
or skill folder path… or GitHub/zip URL", plus **Browse…** (pick a
SKILL.md file), **Browse folder…** (pick a skill folder), **Import**, and
**Cancel**. Browsing and submission use separate rows, and the list's Sort and
Import actions stay readable in the narrow Skills pane. A `http(s)://` value
fetches the skill from that URL.

You can open Import while a Skill is selected. Save or discard any unsaved
edits first. After an error, focus returns to the path; after a successful
import, it moves to **Review…**. Cancelling the candidate chooser returns to
the preserved path. These returns respect a later keyboard focus change.

Only one skill import runs at a time. While Chatbook shows
`Inspecting/importing…`, the path, Browse, Browse folder, Import, and Cancel
controls are disabled. Library navigation remains available: leaving the
Skills list does not cancel filesystem or network work, and returning shows
the accepted import's current state or actual result. A forced repeat submit
is refused with `An import is already in progress.` The result stays available
until you choose **Cancel**, open **Review…**, or begin a new import draft.

If the import is still running after about three seconds, the line becomes
`Inspecting/importing… · still working · Cancel` and a **Cancel** button
appears under it. Pressing it stops the wait and leaves
"Import cancelled · check the skills list before retrying." — the import
itself runs on a worker thread that cannot be interrupted, so it may still
have landed, which is why the receipt says to check rather than promising
nothing happened. The list behind that receipt is re-read when the cancel
settles, so what it shows is the state after the run, not before it.

Chatbook inspects a folder or archive before importing it:

- A package with one installable skill proceeds to import and trust review.
- A repository containing several skills opens **Choose one skill to import**.
  Select one subdirectory and press **Import skill**; Chatbook never chooses or
  batch-imports candidates. **Cancel** returns to the preserved import draft.
- A valid repository with no installable skill reports `This repository is a
  framework, not an installable Codex skill.` The row offers only generic next
  steps: choose a subdirectory containing `SKILL.md`, use project instructions,
  use the framework's external CLI outside Chatbook, or create a separately
  reviewed wrapper skill.
- A malformed or unsupported package is not imported. A remote fetch or access
  failure offers **Retry** without displaying URL credentials, signed queries,
  response bodies, or raw exception details.

Remote candidate selection uses the already-inspected download; Chatbook does
not fetch the branch again after you choose. Import still copies only the
selected skill into the local skill store and never executes repository code.

- Success: `Imported "name" · re-review it in the trust panel`, with a
  follow-up button `Review "name"…` that jumps straight to its trust
  panel. **Every import lands trust-pending** — it cannot run until you
  review and approve it.
- Failures you may see: "Could not find that file or folder.", "No
  SKILL.md found in that folder.", "Could not read that file.",
  "Unsupported file type.", "Skill import is unavailable.", and
  `Skipped — a skill named "name" already exists.`

### Project skills (`.SKILLS/`)

A project with a `.SKILLS/` (or `.skills/`) folder at its root can offer its
skills for import automatically instead of one-at-a-time manual imports. The
convention: each skill is either a subdirectory containing a top-level
`SKILL.md` (skill name = the directory name) or a loose `*.md` file (name
derived from the filename). Anything else in the folder — a subdirectory
without `SKILL.md`, a non-markdown file — is listed as skipped with a
reason, never silently ignored. A symlinked `.SKILLS/` directory, or a
symlinked entry inside it, is refused.

Chatbook offers to import from `.SKILLS/` at two moments, never silently:

- **App startup**, when launched from inside such a project (or a
  subdirectory of one — the search walks upward looking for `.SKILLS/`,
  stopping at the first ancestor containing `.git`, at your home folder, or
  at the filesystem root).
- **After creating a workspace** bound to a folder that contains `.SKILLS/`
  (the folder row in the "New Workspace" dialog shows "— contains N project
  skill(s)" while you're adding it).

The prompt lists each discovered skill with a checkbox — **new** entries
checked by default, entries that match an **already installed** skill name
left unchecked (an existing skill is never silently overwritten), and
**invalid** entries (a bad name, or a file that can't be read) shown
unselectable with a reason. Unparseable frontmatter is not one of those
reasons — a skill file whose frontmatter can't be parsed still imports
fine, just with an empty description (matching how a manual import treats
the same case). **Import selected** runs the same importer as a manual
import; **Not now** declines for this launch only — you're asked again only
if the project's skill set actually changes (a new or removed skill file
changes its fingerprint); **Never for this folder** declines permanently for
that project. Declining or importing from either trigger (startup or
workspace creation) is remembered for both.

**Every import still lands trust-pending, exactly like a manual import** —
the prompt states this up front ("Imported skills require a one-time trust
review in Library ▸ Skills before they can run") because a project-imported
skill is otherwise indistinguishable from any other skill in the list. The
result view's **Review in Library ▸ Skills** button brings you straight
here to review and approve them (see [Trust panel](#trust-panel) above).

The whole feature can be turned off — no scanning, no prompts, at either
trigger — with `[skills] project_skills_prompt_enabled = false` in
`config.toml`; it defaults to on. This does not affect the manual
**Import skill…** row above, which is always available regardless of this
setting.

### Editor

The editor opens in **Basic** by default. **Show advanced** reveals the
technical controls; **Show basic** returns to the concise view. The choice is
remembered for this profile. Switching views does not rebuild the draft, so
text, undo history, focus, and scroll position stay intact.

```text
Basic                                  Advanced
┌──────────────────────────────┐       ┌──────────────────────────────┐
│ Name                         │       │ Basic fields remain mounted  │
│ Description                  │       │ Run context                  │
│ Instructions                 │       │ Restrict tools   [Filter…]   │
│ You can invoke       [on/off]│       │ ┌ SelectionList (bounded) ┐  │
│ Agent can invoke     [on/off]│       │ │ [x] calculator          │  │
│ Argument hint (when useful)  │       │ │ [x] old-tool unavailable│  │
│ Trust summary / safe action  │       │ └──────────────────────────┘  │
│              Show advanced ▶ │       │ Supporting files / metadata  │
└──────────────────────────────┘       │ ◀ Show basic                  │
                                       └──────────────────────────────┘
```

Basic fields:

- **Name** — editable while creating. Existing Skills cannot be renamed;
  create a new Skill instead.
- **Description** — optional list summary.
- **Instructions** — the Skill's `SKILL.md` body.
- **Supporting files & scripts** — inline authoring for text supporting files
  and runnable scripts (see [Supporting files & scripts](#supporting-files--scripts) below).
- **You can invoke** and **Agent can invoke** — independent choices. Turning
  both off makes the Skill reference-only; the editor says so explicitly.
- **Argument hint** — shown when user invocation is enabled.
- **Trust** — a healthy Skill is one compact line plus **View details**.
  Changed, blocked, quarantined, script-enabled, or otherwise actionable
  safety states expand automatically in Basic and Advanced.

Advanced adds:

- **Run context** — inline in this conversation or forked to a sub-agent.
- **Restrict tools** — a bounded searchable checklist of eligible builtin and
  enabled local tools. This narrows what the Skill may use; it never grants a
  permission. Imported unavailable names remain visible and selected. Merely
  opening, filtering, or switching views does not rewrite the stored ordered
  allowlist, including duplicates and unknown names.
- **Technical warnings** and read-only supporting-file summary.
- **Imported model metadata** — read-only and shown only when present; it is
  preserved when saving but is not a runtime model selector.

Warnings appear above the actions when they apply: `Name shadows a
built-in command/tool ("name") — it will not be invocable as /name or as
an agent tool.` and `Saving marks this skill "needs review" — re-approve
it in the trust panel after saving.`

Actions follow the draft lifecycle instead of showing one permanent toolbar:

| State | Available actions |
|---|---|
| New | **Save skill**, **Cancel** |
| Saved, unchanged | **Back to list**, **More actions** |
| Saved, changed | **Save changes**, **Discard changes** |
| Changed elsewhere | **Reload** |
| Delete confirmation | **Delete**, **Cancel** |
| Saving/deleting | Progress plus a readable unavailable reason |

**More actions** contains **Delete** only for a clean saved Skill. Esc closes
the disclosure before leaving the editor. Delete confirms inline with
`Delete "name"? This removes the skill's directory and cannot be undone.`
(naming the supporting files too, when it has any). Save status lines match your live trust posture —
`Saved — review and approve in the Trust panel below before running.`,
`Saved — set up skill trust below before running.`,
`Saved — unlock skill trust below to review and approve.`, or
`Saved. Review trust before using this Skill with the agent.` — alongside
error messages such as "A skill with this name already exists.", "Skill name
must use lowercase letters, numbers, and hyphens.", "This skill is blocked by
trust review — approve it in the trust panel before saving.", or "Couldn't save
this skill. Try again." If the skill changed elsewhere while you were
editing, a banner offers one way out: "This skill changed elsewhere —
Reload discards your edit and refetches it." with a **Reload** button.
Leaving with unsaved edits is refused: "Unsaved skill changes — Save or
Discard changes first." Quitting with **Ctrl+Q** asks 'Quit and discard
unsaved changes to "<name>"?' instead, with **Keep editing** selected.
**Discard changes** returns to the saved Skill list
without writing the draft; **Cancel** abandons a new Skill and returns to Browse
Skills. After an existing Skill saves, keyboard focus moves from Save to **Back
to list**. A field or pane selected while saving keeps focus. Text entered while the write is running stays marked unsaved; save again to persist it.

#### Supporting files & scripts

In both **New skill** and **Edit** modes, the **Supporting files & scripts**
section below the instruction body lets you author text files and helper scripts
directly inside the skill bundle:

- **Add a custom file:** enter a bundle-relative POSIX path (for example,
  `scripts/tool.py` or `references/api.md`) and press **Add file**.
- **Add a starter script:** press **+ Python script** or **+ Shell script** to
  stage a non-colliding starter under `scripts/` and open it in the file editor.
- **Remove a file:** select an editable file and press **Remove file** to stage
  its deletion. Removing the last file in a subdirectory prunes empty ancestor
  folders inside the skill directory when saved.
- **Live runnability notes:** selecting a file displays whether it is runnable as
  a skill script. Scripts resolved on the scrubbed POSIX sandbox `PATH`
  (`/usr/bin:/bin`, such as `/usr/bin/python3` or `/bin/sh`) report
  `Runnable via <interpreter> (stdlib, POSIX sandbox)`; non-POSIX hosts report
  `Reference file (script execution is POSIX-only)`; non-script files (such as
  Markdown references) report `Reference / supporting file`.
- **Atomic save and binary preservation:** staged additions, edits, and
  deletions are committed atomically alongside `SKILL.md` when you press
  **Save skill** or **Save changes** (or **Ctrl+S**). Case-insensitive path
  collisions and NUL bytes are rejected inline; failed creates clean up partial
  directories automatically; existing **binary** files in the bundle stay
  read-only and are preserved untouched across saves.
- **Post-save Trust CTA:** saving a new or modified bundle lands untrusted and
  updates the status line with the exact next action for your trust state
  (**Set up skill trust**, **Unlock**, or **Review changes** → **Approve** in
  the Trust panel below).

### Files

Select **Files** to see supporting-file paths relative to the Skill folder,
their byte sizes, and a **binary** label for binary files. An empty file is
listed as **0 bytes**; a Skill without supporting files says **No supporting
files.** The instruction body in `SKILL.md` is available under **Edit**.

This is a read-only inventory of file metadata. Long paths wrap. With focus
in the Work pane, use **Up/Down**, **Page Up/Page Down**, or **Home/End** to
scroll. **Home** brings the mode controls back into view after a long list.
Use **Tab/Shift+Tab** to reach **Files** or **Edit**, then **Enter** to select it.

Switching between **Edit** and **Files** preserves unsaved description and
instruction changes. Return to **Edit** to save or discard them. Viewing the
inventory does not change the supporting files or their trust approval.

### Applying an Agent Lesson proposal

Console may prepare an exact improvement proposal for a Chatbook-managed local
skill after a foreground **Approve once** review. It cannot save the proposal or
change trust itself. The returned proposal names the skill and records the
public ID, current version, current trust state, current content digest, exact
replacement text, verification, and evidence Note IDs.

To apply it, open that same skill here and confirm that its current content and
version still match the proposal. Paste the exact replacement into
**Instructions**, then choose **Save changes**. A stale version is refused rather
than overwriting a newer edit. A successful save increments the version and
marks the skill as needing review; scroll to **Trust**, choose **Review changes**,
inspect the content, then **Approve** and enter the trust passphrase. Only after
that re-trust may the skill run again. You can then ask the foreground agent to
re-read the skill and verify the result.

Subagents can return evidence and candidate wording, but cannot open a promotion
approval or apply it. Raw workspace file tools do not reach this managed store.
Rejected, stale, failed, and applied outcomes remain non-authorizing unless you
separately approve recording them in an ordinary Agent Lesson Note.

### Trust panel

Below the editor, the **Trust** section shows the skill's state on one
line — "Trust: trusted", "Trust: not initialized", "Trust: locked",
"Trust: changed since trusted baseline", "Trust: new untrusted file",
"Trust: trusted file missing", "Trust: manifest cannot be verified",
"Trust: unsupported file path" — with the changed file names in
parentheses when something differs from the trusted baseline.

- **First run** — before anything else works you see: "Local skill trust
  hasn't been set up yet. Set a trust passphrase to start reviewing and
  approving local skills — current local skill files become the trusted
  baseline." **Set up skill trust** opens the "Set Up Local Skill Trust"
  dialog, which asks for a new passphrase twice. Later sessions unlock
  with the "Unlock Local Skill Trust" dialog instead.
- **Review changes** — captures the changed files and shows their current
  content, one `── filename ──` block per file (binaries show
  `(binary file — N bytes, sha256 …)`; removed files show `(deleted — no
  longer on disk)`). The preview caps at 20 files and 4,000 characters per
  file; anything past a cap ends with "… truncated (N chars total) — open
  the file on disk to read the rest." or "… N more files omitted — open on
  disk to review."
- **Approve** — enabled only after a review is captured. It asks for your
  passphrase ("Approve Reviewed Skill Version": "Enter the local skill
  trust passphrase to make the reviewed files the new trusted baseline.").
  If the files changed again in between: "Skill files changed after the
  review was captured, so it was discarded. Press Review changes again,
  then Approve." Review stays visible while the captured preview expands.
  Successful approval returns keyboard focus to the **Trust** tab and refreshes
  the skill's state in Items.
- **Unlock** — enabled only while trust is locked for the session.
- **Scripts** — the panel states either "Scripts: you are asked to confirm
  each time this skill runs a script." or "Scripts: this skill may run its
  bundled scripts without asking. Any change to its files cancels this
  automatically." A standing grant (given from Console's confirm card) can
  be withdrawn here with **Revoke script access**.

## Common tasks

1. **Create a skill.** Rail **Create ▸ New skill**, type a name (lowercase
   letters, numbers, hyphens), write the Instructions, **Save skill** (or
   Ctrl+S). Then
   scroll to the Trust panel, **Review changes**, **Approve**, and enter
   your passphrase — now `$name` runs in Console.
2. **Import from a GitHub URL.** In the list, click **Import skill…**, paste the
   URL into the input, click **Import**, then click the `Review "name"…`
   follow-up to review and approve it.
3. **Set up skill trust.** Click **Set up skill trust** (in the list
   header or a skill's Trust panel), choose a passphrase in "Set Up Local
   Skill Trust", and enter it twice. Existing skill files become the
   trusted baseline.
4. **Review and approve a changed skill.** Open the skill (the list marks
   it **⚠**; the header's **Review** button jumps to the first one), press
   **Review changes**, read the per-file blocks, press **Approve**, and
   enter your passphrase.
5. **Revoke script access.** Open the skill, scroll to Trust, check the
   "Scripts:" line, and press **Revoke script access** — Console goes back
   to asking on every script run.
6. **Apply a reviewed Agent Lesson proposal.** Re-check the proposal's skill,
   version, trust state, and current digest; paste its exact Instructions;
   **Save changes**; then **Review changes** and **Approve** the new trust
   baseline. If anything is stale, stop and request a fresh proposal.

## Keyboard & commands

| Key | Action |
|---|---|
| Ctrl+S | Save — only when the open Skill is new or has changes |
| Esc | Close More actions first; otherwise return to the Skills list |
| Tab / Shift+Tab | Move through the current Basic or Advanced controls |
| Arrow keys / Space | Move and toggle items in the Advanced tool checklist |

Both keys act only inside the skill editor; elsewhere in Library they pass
through (Esc also cancels the passphrase dialogs).

## Related settings & docs

- [Agent runs & tools](../console/agent-runs-and-tools.md) — running
  skills with `$name`, listing them with `/skills`, and the agent-side
  install/script confirm cards. When Console refuses a skill as untrusted,
  this panel is where you approve it.
- [Skills script execution](../../Features/Skills-Script-Execution.md) —
  deep dive on how bundled scripts run and are sandboxed.
- [ADR-376](../../../backlog/decisions/376-console-new-skill-proposals-and-bundle-authoring.md) —
  architecture decision governing Library bundle authoring and Console
  `propose_new_skill` boundaries.
- [Library](../library.md) — the surrounding screen; [Prompts](prompts.md)
  are the simpler cousin (inserted text, no trust or execution).
- Trust itself lives in a local, passphrase-protected store on this
  machine, not in `config.toml`. The one config key this panel's flow does
  read is `[skills] project_skills_prompt_enabled` (default `true`) —
  see [Project skills](#project-skills-skills) above. Guide index:
  [index](../index.md).

## Quirks & troubleshooting

- **The "Chunking Lab | Try selected text" strip is not part of this
  canvas.** It paints under the header on every Library canvas and opens a
  full-screen developer tool for comparing chunking strategies; Escape does
  not leave it. See [Library overview](../library.md); demoting it is
  tracked as task-32064.

- **Renaming isn't supported.** The Name field is locked on existing
  skills — create a new skill and delete the old one instead.
- **Every import needs review**, even one you wrote yourself on another
  machine — imports always land trust-pending, and saving any edit marks
  the skill "needs review" again. This is by design.
- **Trust is per-machine and passphrase-based.** Approvals don't travel
  with the skill files. If you forget the passphrase, **Reset skill
  trust…** starts over — every skill drops back to needing re-approval,
  but "Your skills are not deleted."
- **The review preview is not a diff** — it shows current file content
  as-is (the trust store keeps fingerprints, not old text), capped at 20
  files / 4,000 characters each.
- **"Trust: manifest cannot be verified"** — the panel says "The local
  skill trust manifest can't be verified, so this skill stays blocked.
  Reset skill trust to start over -- your skills themselves are not
  touched."
- **"Trust: unsupported file path"** — the skill has nested folders or
  links; the panel names the on-disk location to open, flatten, and
  re-check.
- **Model override does nothing yet** — it is kept only so SKILL.md files
  round-trip without losing the field.
- **Skills imported from a project's `.SKILLS/` folder are quarantined like
  any other import** — a fresh `$mention` of one in Console is refused with
  a pointer back here until you review and approve it; the import prompt's
  header says this explicitly, but it's easy to miss.
- **`.SKILLS/` scanning is opt-out, not opt-in** — set `[skills]
  project_skills_prompt_enabled = false` in `config.toml` if you don't want
  Chatbook checking project directories for skill folders at startup or on
  workspace creation.

—
*Verified against dev @ bd05a692a — 2026-07-31*

*Verified against feat/library-queue-batch @ 0662e09f5 — 2026-08-11
(task-14902: the list's sort control converged on the Library
chooser-strip pattern (press → Name / Status with ✓ on the active one,
direct pick, Escape cancels); the editor's three two-state switches stay
one-press toggles with their full option set now on the label —
"User can invoke: ✓ yes ⇄ no" — so the option space is on screen.)*

*Verified against feat/project-skills-import @ 964cb04df — 2026-08-18
(task-18705: documented the new "Project skills (`.SKILLS/`)" convention —
per-project discovery at startup and workspace creation, the fingerprint
gated prompt ledger, the quarantine/trust-review expectation, and the
`[skills] project_skills_prompt_enabled` kill-switch.)*

*Verified against fix/media-riders-n — 2026-09-07 (task-31951: the Skills
reader's two pane grips are one column each, painting `‹`/`›` instead of the
five-column `<---`/`--->` run; opened live at 235x52.)*

*Verified against fix/library-crit8-polish-shell — 2026-09-08 (task-32058: an
accepted skill import now updates the rail count **and** the mounted list in
place — the list previously kept its old rows until you left the Skills row and
came back.)*

*Verified against fix/library-crit8-docs — 2026-09-08 (task-32073: the
Library-wide "Chunking Lab | Try selected text" header strip, which paints
on this canvas too, was undocumented everywhere; it is described once on
the [Library overview](../library.md) and cross-referenced here. No other
claim on this page changed.)*

*Verified against fix/library-crit8-waits — 2026-09-08 (task-32055: a skill
import that outlives the patience window offers Cancel and never blocks
leaving the screen).*

*Verified against fix/library-crit8-riders-a — 2026-09-10 (task-32102: a
cancelled import refreshes the skills list its own receipt tells you to
check.)*

*Verified against fix/library-crit9-shell — 2026-09-10 (task-32223: a list
row carries its trust state as a word, so an approved and an unapproved skill
no longer paint alike; task-32217: with no skill open the list takes the
columns the "Select a skill to inspect it here." pane was holding).*

*Verified against fix/library-crit10-pagers — 2026-09-11 (task-32363: the
trust banner says that with no trust store every skill reads "needs review",
so an approval made earlier is unverifiable rather than lost; task-32354: the
Skills pager drops "Page 1 of 1", its boundary reasons and the two dead
controls when everything fits on one page).*

*Verified against feat/character-card-tools @ d35ffeaa04 — 2026-09-25
(TASK-32954: "Built-in skills" added — the Built-in badge, the read-only
preview with **Customize** and **Enabled**, "Built-in · Disabled" rows, and
"overrides built-in" on a customized copy; the trust banner now says only
the skills you added read "needs review").*

*Verified against feat/skill-authoring-and-console-proposals — 2026-12-10
(ADR-376: added inline **Supporting files & scripts** authoring with **Add file**,
**+ Python script**, **+ Shell script**, **Remove file**, live POSIX/stdlib
runnability notes, atomic save with `SKILL.md`, binary preservation, and
post-save Trust CTA status copy).*
