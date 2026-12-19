# Lessons: backlog, git and tooling traps

Mechanical traps in the task board and the plumbing around it. Cheap to avoid once
known, expensive to rediscover. Every entry states the incident that produced it.

## Moving one markup-census site: edit the TSV by hand, never `--write` (TASK-34100.20, 2026-12-11)

**Incident.** TASK-34100.20 moved `SetupWizardProvider` out of `app_command_providers.py`, so its one `notify_interp` row in `scripts/markup_interpolation_census.tsv` had to follow it to `tldw_chatbook/UI/setup_command_provider`. `scripts/check_markup_interpolation.py` failed on the "new" site and suggested `--write`. On dev 967ed291ad that rewrote about a hundred lines the change never touched: it dropped the file's 2026-10-10 header comment, deleted about 70 rows for code since deleted or fixed (`Tools_Settings_Window`, `chat_message_enhanced`, `speech_playback_mixin` ...), lowered four counts and re-sorted the `mcp_profile_actions` rows. The checker fails only on growth, so dev carries those stale rows without going red, and a regeneration ships them all in an unrelated PR.

**What to do.** When a pinned site only moves, delete its old row and add the identical row under the new module path, beside its sorted neighbours, then run the checker without `--write`. Leave a full regeneration to a change whose job is the census.

## Check "this lane never touched it" before taking one side of a merge whole (TASK-33621.34, 2026-11-23)

**Incident.** 35b8300999 merged origin/dev into PR #2594's branch (fix/approval-wave-b-card) on 2026-09-11. Its message says "console_message_actions.py: this lane never touched it (ours == merge base), dev's version taken". The premise was false. 47a613e375 (TASK-32279), on that same branch the day before, had added the "Sent to the model" label for refused tool markers in that file. Taking dev's copy reverted all three of its hunks, and the PR merged without them. The pin `test_refused_tool_marker_says_the_body_went_to_the_model` was red on dev for about ten weeks, because no PR lane ran its file. A verifier found it by hand.

**What to do.** Before taking one side of a conflicted (or suspiciously clean) file whole, list what the lane did to it:

```bash
git log --oneline $(git merge-base HEAD <incoming>)..HEAD -- <file>
```

Empty output means "ours == merge base" holds, and taking theirs loses nothing. Any commit listed is work that taking theirs will revert, so re-apply it on top of their copy. Afterwards, check that the lane's pins for that file still pass. If no lane runs them, a revert like this one is only found by hand.

## Sweep cited ids by reading each distinct blob once, not with `git grep` across every ref (round 20 filing, 2026-11-22)

**Incident.** Round 20's backlog fix (5083c52f7b) needed the highest task id cited anywhere, including ids cited in text before their task file lands. A `git grep` for task ids across the 723 ref tips ran for more than 12 minutes at load average 33. The tips share almost all of their files, so `git grep` read the same blobs once per ref. Listing the blob ids at every tip, keeping the distinct ones (93,746 blobs under the directories that cite ids), and scanning them in one `git cat-file --batch` pass took minutes. The round's filing sweep used the same method on 1,104 refs at load 12-15, listing each tip's whole tree (the command below without its path filter): 101,427 distinct blobs, listed in 3 min 17 s and scanned in 4 min.

**What to do.** Take file names from `git rev-list --objects --all` (6 s here). For content, read each distinct blob once. This replaces the per-ref `git grep task-NNNNN` content check in "Task IDs collide constantly" below whenever there are more than a handful of refs:

```bash
git for-each-ref --format='%(refname)' | while read -r r; do
  git ls-tree -r "$r" -- backlog Docs tldw_chatbook Tests scripts .github | awk '$2=="blob"{print $3}'
done | sort -u > blobs.txt
git cat-file --batch --buffer < blobs.txt | LC_ALL=C grep -aoiE '(task|draft)-[0-9]+' \
  | tr '[:upper:]' '[:lower:]' | sort -t- -k2,2n -u | tail
```

Sort on the number, not the whole string: a plain `sort` puts `task-100` before `task-99` (see `sort -n` under "Task IDs collide constantly"). Do not narrow the pattern to today's id range either; a `4[0-9]{4}` pattern would miss 50000 and up. Scan the worktrees' uncommitted `backlog/` files separately. Before treating a match as an id, check its context and read past non-ids at the top of the sorted list: the uncapped pattern also catches date-stamped names such as `draft-20260926` (a receipt path quoted in TASK-25907.18), and round 20's largest match under the old `4[0-9]{4}` pattern, Task-46066, is quoted in DRAFT-42312's renumbering note as an asyncio task name, not a task.

## A "page has no section for X" finding can be a section a squash deleted (TASK-41526, 2026-11-19)

**Incident.** TASK-41101's stamp sweep reported that no User Guide page covered Change Review's commit and push dialogs, and TASK-41526 was filed to write them. `console/agent-runs-and-tools.md` had a full "Git actions in change review" section, kept current by TASK-19701 and TASK-19703, until 6a6242ce3a (2026-09-12) squashed a feature branch onto dev. That squash removed 16 headings from the page. Thirteen came back later. Three never did:
- "Git actions in change review", until TASK-41526 wrote its replacement, "Commit and push from the working tree";
- "Reviewing or undoing a turn's changed files";
- "Queued progress from sub-agents", which 827b622638 added (`report_to_supervisor`, **Agent → Progress: N queued**, **Discard selected**). The feature still ships (`Agents/fleet_message_tools.py`).

The sweep only saw the leftover stamps that named the lost section; a review of the fix found the third loss. Run at b6f1d45fcf, the first `comm` command below prints the 16 headings the squash removed, and the second prints these three.

**What to do.** Before writing a "missing" section, run `git log -S "<a phrase it would contain>" -- <page>`. A hit means the section existed. Restore its text and re-check every sentence against current code; do not write the section from scratch, and do not paste it back unchecked. When the deleting commit is a squash or rebase, the same commit may have taken sibling sections. Diff the page's headings across that commit to see everything it removed:

```
comm -23 <(git show <sha>^:<page> | grep '^#' | sort -u) <(git show <sha>:<page> | grep '^#' | sort -u)
```

Then compare against today's page to see which of those headings are still missing:

```
comm -23 <(git show <sha>^:<page> | grep '^#' | sort -u) <(grep '^#' <page> | sort -u)
```

## A "shrink by N lines" criterion goes stale when another PR moves part of the code first (TASK-36950.3, 2026-11-13)

**Incident.** TASK-36950.3's AC #2 asked for `_run_one` to be "at least 1,800 lines shorter". The architecture review had measured the fleet closures at about 1,900 lines on 7a5e2513c5. Before the Phase 4 base, d4733e97a5, an unrelated workflow commit, had already moved about 450 lines of `_launch_fleet_child`'s body into `AgentService` methods. Moving every fleet closure at the base could then remove only about 1,607 lines. The implementer had to stop with NEEDS_CONTEXT, and the coordinator ruled to fold TASK-36950.4's run-log tools into the same PR to reach the number.

**What to do.** Before starting a task whose criterion is a size delta measured at an older sha, re-measure the named pieces at your base. Add up what the scoped move can remove at most, including the lines that must stay behind (constructor call, late-bound assignments). If that total is below the target, ask for a ruling before writing code. `git log <filing-sha>..<base> -- <file>` shows who moved what.

## PowerShell validation errors need terminating semantics (TASK-35644, 2026-10-19)

**Incident.** Cleanup of 20 exact completed diagnostic roots used the unsupported
`Split-Path -LiteralPath ... -Parent` combination. Its parameter errors were
nonterminating, so the intended parent-validation expression did not stop the
script. All removed targets were the intended disposable roots; a corrected
post-check verified every parent, prefix and absence. The receipt retains the
error rather than claiming that initial validation succeeded.

**What to do.** Use `$ErrorActionPreference = 'Stop'` before filesystem validation
and `[IO.Path]::GetDirectoryName()` for an absolute path's parent. Check every exact
target before starting a separate removal loop in the same shell.

---

## `git grep -E` has no `\b`: a zero-hit id sweep is a bug, not a clearance (TASK-33910.4 B2b Task 15, 2026-10-29)

**Incident.** B2b Task 15 swept every ref for the follow-up task ids it was
about to assign, with `git grep -E` and `\b` word boundaries. The first sweep
returned zero hits silently and read as "all 303 ids free". POSIX ERE has no
`\b`, so the pattern matched nothing; a sanity check on an id known to exist
also returned nothing. One alternation grep over all refs (one pattern listing
every id, without the boundary, or with `-P`) replaced 303 per-id greps that
took minutes each.

**What to do.** Sanity-check any zero-hit sweep on a value you know is present
before reading zero as clear. Prefer one alternation pattern over a loop of
per-id greps, and avoid `\b` in `-E` patterns (use `-P`, or match the delimiter
explicitly).

---

## Autosquash with the shared rerere cache replays other sessions' resolutions (TASK-33910.4 B2b plan dry run, 2026-10-27)

**Incident.** The B2b plan's dry-run rebase used `--autosquash` in a worktree
whose `.git` shares the main checkout's rerere cache. The rebase replayed 1,119
recorded resolutions from other sessions' conflicts into this branch's
conflicts, silently, before any file was inspected.

**What to do.** Disable rerere for a rebase in a shared-`.git` worktree
(`git -c rerere.enabled=false rebase ...`) unless the recorded resolutions are
yours, and read `git rerere status` before trusting an automatically resolved
conflict. A conflict that resolves itself in a shared cache was resolved by
someone else, for some other branch.

---

## A removed worktree path can make Git operate on a parent checkout (TASK-31985, 2026-09-07)

**Incident.** A broad worktree cleanup stashed active TASK-31985 packaging changes
and then removed its registered checkout. With the task directory and its `.git`
metadata gone, Git invoked from a surviving descendant path could walk upward and
resolve the unrelated main checkout. Work stopped before further mutation; the exact
stash OID `3de040179723f7ae95dbbf2d63cf73bfff753771` and an external patch preserved the
changes, which were resumed in a self-contained local clone.

**What to do.** Before any recovery mutation, run `git rev-parse --show-toplevel` and
compare its exact output with the intended checkout. Preserve active changes by
immutable stash/patch identity outside disposable worktrees before cleanup or
recovery. A directory path alone does not prove which repository Git will mutate.

---

## A stale premise can be fixed by a predecessor while its enumerated tests re-break for newer reasons (TASK-22280, 2026-10-02)

**Incident.** TASK-22280 was filed 2026-08-24 against dev `983aa5878` for 12
red migration tests caused by `add_message` writing v48's
`assistant_generation_state` into pre-v48 historical-bootstrap fixtures. The
next day TASK-21441 (PR #2082) landed the per-schema
`_messages_insert_statement` fix and measured those files red-to-green. Five
weeks later, verifying the task at dev `e92b01515f` found 8 of them red again
— every failure traced to LATER drift, none to the filed mechanism: seeding
now died in `soft_delete_message`/`update_message` on the v56
`console_trace_graph_epoch` table, and the hot-writer interleave/static-guard
tests went blind after `add_message` became a thin wrapper. Both successor
defects were already filed (TASK-33371, TASK-33621.36). Fixing either under
TASK-22280 would have put three tasks' hands on the same reds.

**What to do.** When a task's named cause no longer reproduces at your base,
attribute EACH enumerated red to a mechanism before designing anything: a red
test is not evidence the filed bug is alive. Sweep the board for the defects
you do find — if later drift already has an owner, close your task with the
attribution and the measured timeline instead of re-fixing under a dead
premise; the AC's "tests pass" clause gets annotated with when it was true and
who owns the re-breakage, not silently re-ticked or left as a zombie.

---

## Task IDs collide constantly — sweep every remote, not just dev

**What happened.** This has recurred **ten-plus times**. Most recently, in one session:

- IDs verified free against `origin/dev` and the local worktree still collided with
  `feat/watchlists-phase-a-data-foundation`. True max across all 101 remote refs was
  **699**, while dev's view said 686.
- The backlog CLI auto-assigned **703** — already taken **on dev itself**.
- An earlier ID collided with dev's own task of the same number, filed by another agent
  mid-session.
- PR #1448 exposed a duplicate already merged to `dev`: QwenCloud had claimed
  `TASK-3603` first, then the Watchlists phase-3 task reused it the next day. The
  branch that finally tripped Backlog Guard did not introduce either side of the
  collision; fixing the gate required tracing both files' add commits and renumbering
  the later task to `TASK-3791` across its code, tests, plan, and task record.

- **2026-08-10, supervisor-fleet PR 2a.** Two distinct failures in one branch. (i) The
  branch was cut from dev *before* a `task-3401` renumber merged, so Backlog Guard went
  red on a duplicate **dev had already fixed** — the branch introduced neither side, and
  the fix was `git rebase origin/dev`, not renumbering anything. (ii) A task filed
  mid-session as `13213` collided with a task another session landed on dev while the PR
  was in flight. The ceiling moved from **13,212 to 14,826 in a few hours** of concurrent
  work — an ID scanned at the start of a long PR is not safe at the end of it.

- **2026-08-11, RAG P2ab arc (TASK-15020).** Three collisions in ONE arc, and the gap
  widened each time. Task 1: the CLI offered `14913` against a true max of `14920`.
  Task 5: the CLI offered `15021` while the global max was `15270` — the brief had
  carried a "next safe id" estimate of ~15021 derived hours earlier, and it was **249
  short**. Task 9: the CLI offered `15401` against a true max of **15482**, swept live
  across 166 worktrees and 39 remote refs. Every offer was plausible; every one was
  wrong, by 7, then 249, then 81. The Task-5 lesson bears repeating on its own:
  **never pass a "next safe id" between tasks in a brief** — an ID is only safe at the
  instant it is derived, so re-derive it at filing time.

- **2026-08-23, Console private scratch.** A task added at 08:11 as
  `TASK-21161` rebased over a different `TASK-21161` added to `dev` at 10:22.
  The first closeout command, `backlog task edit 21161 -s Done`, reported
  success but resolved the later task file; the Console task visibly remained
  In Progress. Add-commit provenance applied the older-arrival rule, the later
  startup-order task moved to `TASK-21163`, and every reference moved with it.
  The extra guard is important: after any rebase, verify the CLI's printed
  **file path**, not merely its success message or requested ID.

Checking `origin/dev` *feels* like diligence. It is not: parallel agents hold IDs on
unmerged branches. And a *green* Backlog Guard at branch time proves nothing later —
a duplicate can arrive from dev moving underneath you, in which case rebasing is the
fix and renumbering is actively wrong.

**Cheap habit that makes the collision visible before it costs anything:** create one
throwaway task FIRST and read which ID the CLI assigned it. That is the CLI's answer,
exposed before it is attached to anything real — delete the probe, then leapfrog past
the swept maximum. All three P2ab collisions were caught this way, and no file ever
carried a bad number.

- **2026-08-31, hermes parity filing.** The sweep script itself was wrong and reported a
  **false-low maximum**. The regex `s#.*task-([0-9]+)([.-].*)?\.md$#\1#p` requires the
  character after the digits to be `.` or `-`, but task filenames are
  `task-25712 - Console-….md` — a **space**. Every space-separated filename was silently
  dropped, so the sweep answered **23113** when the true max was **25835**. Nothing errored;
  the number just looked plausible. The CLI probe is what exposed it: it offered **25714**,
  which is *above* the swept "max" — an impossible answer that proved the sweep wrong. Had the
  probe been skipped, the batch would have collided with 122 IDs held by
  `origin/fix/console-ux-review-batch1`. **Match on the id prefix only** —
  `sed -nE 's#.*/task-([0-9]+).*#\1#p'` — and treat "the CLI offers a number above my swept
  max" as proof the sweep is broken, never as CLI error.

- **2026-09-02, Personal Context documentation closeout.** The feature branch resolved
  a newly merged collision by renaming the younger upstream MCP `TASK-27019` to
  `TASK-28228` and assigning `TASK-27019` to the older documentation task. A final gate
  still demanded that every local/remote ref and every worktree contain only the new
  filename. That gate could not pass before merge: `origin/dev` and historical worktrees
  necessarily retained the pre-rename MCP snapshot, even though the proposed merge tree
  was unique and GitHub's Backlog Guard was green. The correct closeout evidence is the
  merge candidate itself: prove the winning task is the sole owner of the ID, the losing
  path is absent, and the renamed task and all inbound references use the replacement ID.
  Historical refs remain useful collision-discovery inputs, but they are immutable
  snapshots—not a uniqueness invariant a feature PR can retroactively repair.

- **2026-09-04, Console rail colour grammar (TASK-31429, formerly 31420).** A
  one-command sweep, `git log --all --diff-filter=A --name-only -- backlog/`,
  reported max **31419** and "0 files named task-31420" — and was wrong on the
  second count within the hour: PR #2383 had landed a *different* `task-31420`
  on dev as a **merge commit**, and `git log` without `-m` lists no file adds
  for merge commits, so the sweep could see every branch commit that was still
  around but not a squash/merge-only add. The collision surfaced only because
  another session's memory note named the id. Fix was the older-keeps-id rule
  (theirs: created 19:28; mine: 22:30 → mine renumbered to 31429 with
  provenance). **Sweep with `git ls-tree -r --name-only <ref> backlog/` per
  ref (the loop above) or add `-m` to any `git log --all` shortcut**, and
  re-run the sweep right before pushing — the id was free at filing and taken
  at PR time.

- **2026-09-08, Library decomposition wave-8 close (TASK-32047, formerly 32041).**
  The clean demonstration that a correct sweep is a *snapshot*, not a reservation.
  The close swept 647 refs, found max **32033**, ran the CLI probe (which offered
  **32014** — a false low, already held on an unmerged branch, exactly as this
  section predicts), leapfrogged to 32040/32041, and was right at that instant.
  Twenty-seven minutes EARLIER by `created_date`, dev's `553960448` had minted its
  own `task-32041` in a batch claiming **32041-32046**; `973b4c039` then closed it.
  Two different filenames for the same id, so `git merge` takes both without a
  conflict and nothing goes red until `preflight.sh`'s duplicate-id check runs
  **after** the merge. The eight-wave branch was long-lived, which is the whole
  mechanism: the longer the branch, the more certain the sweep is stale.
  Older-keeps-id resolved it cleanly (dev 14:36 vs ours 15:04 → ours moved to
  32047), and the review caught it before the merge rather than the guard catching
  it after.

  **The sweep command that would have been robust, and now is the one to use:**

  ```bash
  git fetch origin
  git rev-list --objects --all | grep -oE 'task-[0-9]+' | grep -oE '[0-9]+' | sort -rn | head -1
  ```

  One command, no per-ref loop. It walks every blob path reachable from **all**
  refs, so it sees ids in files that were later renamed or deleted, and ids added
  by merge-only commits — the exact blind spot that made the 2026-09-04
  `git log --all --diff-filter=A` sweep report "0 files named task-31420" an hour
  before that id bit. Against this repo it returned **32046** where the per-ref
  `ls-tree`-of-tips loop above returns the same number only when every claimant is
  still a tip. Costs a few seconds; verify the chosen id is free as a **content**
  reference too (`git grep task-NNNNN` across refs), since a task can be cited
  before its file lands. Across hundreds of refs that grep is slow (over 12
  minutes for 723 refs in round 20); use the distinct-blob scan in "Sweep cited
  ids by reading each distinct blob once" at the top of this file instead.

  **And the backstop that actually fires: run `./scripts/preflight.sh` AFTER the
  reconciliation merge, not only before it.** The duplicate-id check can only see a
  collision once both sides are in one tree. A green preflight on the branch before
  merging says nothing at all about this failure mode.

**What to do.** Before filing, sweep **every remote ref** plus every worktree, and
re-check at merge time — dev moves under you. Never trust the CLI's auto-assignment.
When a collision is found after both tasks have started, use add-commit provenance:
the later claimant moves, and every reference in its shipped slice moves with it.

```bash
git for-each-ref --format='%(refname)' refs/remotes/ | while read -r b; do
  git ls-tree -r -z --name-only "$b" backlog/ | tr '\0' '\n'
done | grep -oE 'task-[0-9]+' | cut -d- -f2 | sort -n -u | tail -5
```

Note `sort -n`, not `sort -u` alone. Lexicographic order puts `task-100` before
`task-99`, so a plain sort reports the wrong maximum. This is not theoretical: run
against this repo, the lexicographic version reports **99** as the highest task ID
while the numeric version reports **838** -- it would have collided on essentially
every filing. That mistake was in the first draft of this very file, which is a fair
illustration of why these entries carry their evidence.

**MAX+20 leapfrogging has now failed TWICE against concurrent minting — 2026-08-21
(TASK-19573/TASK-19601).** Seven ids were each claimed by two unrelated task files,
in two internally-clean batches: `16320`, `16322`, `16323`, `16324` (note `16321`
was never duplicated) and `18912`, `18913`, `18915` (note `18914` was never
duplicated). Each batch's minting session DID sweep and leapfrog past an observed
maximum -- that is exactly why every id within a batch was unique. The failure was
that two different sessions performed that sweep against the *same* pre-merge
maximum from different worktrees/branches, so their two leapfrogged blocks
overlapped wholesale. Leapfrogging further (MAX+30, MAX+50, ...) does not fix this
class of failure -- it only widens the window a collision can hide in, because the
race is not "did you leapfrog far enough," it is "did anyone else observe the same
maximum before you merged."

Four of the seven pairs were also **Done vs. Done**, which the standing "a Done
task never moves" reading made unresolvable at the file level -- fixing only the
three resolvable pairs would not have turned the guard green, since the other four
still collided.

**The fix was a tie-break rule, not more distance.** TASK-19601 decided: the
OLDER arrival (by `created_date`) keeps the id regardless of status; the younger
task renumbers, carrying a `## Renumbering provenance` section that names the old
id, with every inbound reference (`dependencies:`, docs, plans, code comments)
moved to match. `.github/workflows/backlog-guard.yml`'s failure message now states
this rule directly, so the next collision is actionable without re-deriving policy
from scratch.

**What to do.** Sweeping and leapfrogging reduces collision probability but cannot
eliminate it while multiple sessions mint ids from an observed maximum
concurrently -- treat every freshly-claimed id as provisional until it lands on
`origin/dev`, and when a collision is found anyway, apply the older-keeps-id rule
instead of trying to out-sweep the next session.

---

## `--ac` does not split on commas — you get one run-on criterion

**What happened.** 2026-07-28, filing task-1261: four acceptance criteria were passed
as `--ac "first,second,third,fourth"`, exactly the shape CLAUDE.md documents
(`--ac "Must work,Must be tested"`). The CLI (v1.44.0) wrote **a single** criterion
whose text was the whole comma-joined string. Confirmed on a trivial control:
`--ac "alpha,beta,gamma"` produces `- [ ] #1 alpha,beta,gamma`, not three items.

A single run-on AC is not a cosmetic problem: it cannot be checked off
independently, so the Definition of Done ("all `- [ ]` changed to `- [x]`") becomes
all-or-nothing and the task stops describing what is actually left.

**What to do.** Pass `--ac` **once per criterion** if the flag repeats, or write the
`## Acceptance Criteria` block into the task file directly and verify with
`backlog task <id> --plain` before moving on. Whichever route, read the rendered AC
list back — the CLI accepted the comma form silently rather than erroring, so nothing
warns you.

---

## `git ls-tree` octal-escapes non-ASCII filenames

**What happened.** Several task titles contain an em-dash. `git ls-tree` emits those
paths as `"…\342\200\224…"`, so comparing its output to real filenames reported
**phantom collisions** for four unrelated tasks — twice in one session.

**What to do.** Use `git ls-tree -r -z --name-only` and split on NUL. That emits raw
UTF-8 paths.

---

## The backlog CLI collapses multiple `--ac` values into one criterion

**What happened.** Passing three acceptance criteria produced a single criterion with
the three joined by commas — on two separate tasks, unnoticed until later.

**What to do.** After filing, re-read the `AC:BEGIN` block. If it collapsed, rewrite the
block directly in the file. Also note the CLI strips some free-form sections, and
backticks in `--notes` are interpreted by the shell — a phrase in backticks vanished
from a task note this way.

**A related trap (TASK-595 Task 10, 2026-07-31).** `backlog task edit <id> --notes "..."`
does not append to an existing `## Implementation Notes` section — it REPLACES the
entire content between `<!-- SECTION:NOTES:BEGIN -->` and `<!-- SECTION:NOTES:END -->`.
A detailed Implementation Notes section written by hand-editing the task file *before*
running the close-out `-s Done --notes "..."` command was silently discarded, confirmed
by diffing the file before and after. Recovered by re-adding the detailed text inside
the same markers, after the CLI's short summary.

**What to do.** Run the CLI `--notes` command first (or use only the CLI's text), then
hand-edit to elaborate — never the other order. Diff the task file after any `--notes`
call to confirm what survived.

**Another instance, 2026-10-04 (TASK-31966).** A status/plan edit discarded the
free-form `## Evidence and scope` section, including the original frozen source
IDs and failed latency measurements. The task diff caught it before commit. The
historical evidence was recovered from the committed file into the CLI-owned
plan markers. Essential evidence must live in an owned section, and every CLI
task edit needs a diff check, not only `--notes` edits.

**Second instance, 2026-09-11 (critique-10 fix wave, task-32057).** Nearly four
years of this file saying so did not stop it. Closing out the pagers branch,
`backlog task edit 32057 --notes "<short summary>"` was run on a task that
already carried hand-written notes for AC#2, AC#3 and AC#4 plus its modified-file
list. The command printed success; the detail was gone. It was recoverable only
because the task file had already been committed — `git checkout HEAD -- "<task
file>"` brought it back, and the short summary was then re-applied by hand inside
the markers. Had the notes been written and not yet committed, they were
unrecoverable: nothing else holds a copy.

The sharpened rule, because "run `--notes` first" is easy to forget an hour into
a close-out: **`--notes` is a create-only flag. On a task that already has an
`## Implementation Notes` section, never use it — edit the Markdown between
`<!-- SECTION:NOTES:BEGIN -->` and `<!-- SECTION:NOTES:END -->` directly.** And
commit the task file before any `backlog task edit`, so git is the backstop the
CLI does not give you.

---

## Never `git add -A` while resolving a rebase conflict

**What happened.** `git add -A` during conflict resolution swept **dev's own renames**
back to their pre-rename names, silently reverting another agent's work. Caught only by
auditing `git ls-files` against `git ls-tree origin/dev` afterwards.

**What to do.** Stage conflicts **file by file**. After any rebase touching `backlog/`,
diff your tree's task filenames against dev's.

---

## Parallel agents in one worktree share one Git index

**TASK-22513, 2026-08-27.** The coordinator staged a two-line plan correction while
the Task 7 implementer was finishing its slice in the same checkout. The implementer
had already staged its production and test files, so the coordinator's next ordinary
`git commit` captured both the plan correction and the complete implementation as
`d5940b6100`. No file content was lost, and a cached-diff audit proved the captured
changes were the intended ones, but the planned commit boundary disappeared and both
agents' reports initially attributed the commit differently. Separate processes and
separate path ownership did not provide separate staging areas: both were writing the
same `.git/index`.

**What to do.** In a shared worktree, serialize every stage/commit operation. Before
committing, require the other actor to stop staging and inspect
`git diff --cached --name-status`; after committing, inspect the commit's path list and
confirm the index is empty. Prefer one commit owner with workers leaving changes
unstaged, or give committing workers isolated worktrees. Explicit path arguments to
`git add` protect the staging action, but they do not prevent an ordinary `git commit`
from including paths another process staged first.

---

## The stash is repo-global — `git stash` in a worktree hands your work to another agent

**task-32057, 2026-09-08.** Measuring whether a test failure was pre-existing, I ran the
textbook A/B inside my own git worktree: `git stash -q`, run pytest, `git stash pop`. The
pop restored two `library_media_*` files I had never touched, and both of my own edits were
gone. `git stash list` then showed my entry present but, seconds later, `git log -1
stash@{0}` named a completely different branch; a sweep of all 39 entries for either of my
files found nothing. A peer agent working in a sibling worktree had pushed its own stash
between my push and my pop, so my pop took theirs and — by the reflog shuffle — mine went
to them. Stashes live in `.git/refs/stash` on the **shared** repository object store; a
worktree gives you a separate working tree and index, not a separate stash stack. Nothing
warns you, and `stash@{0}` is a moving target between any two commands.

**What to do.** Never `git stash` in a repo other agents are working in — the numeric
`stash@{N}` handle is unsafe the moment a second actor exists, and even `git stash push --`
with explicit paths still pushes onto the shared stack. To A/B a change, either commit first
and measure with `git checkout <sha> -- <files>`, or copy the files aside with `cp` and
restore them with `cp` — plain file operations touch nothing shared. If you have already
lost work this way: your untracked files survived (stash skips them by default), the
foreign changes in your tree belong to someone else — save them to a patch and `git checkout
--` them rather than committing them — and re-apply your own edits by hand.

**Same trap, second door (ADR-161 task 11, 2026-09-13).** After committing, the tree was
clean, so `git stash -q` was a SILENT NO-OP ("No local changes to save", entry never
created) — and the paired `git stash pop -q` then popped whatever foreign entry sat at
`stash@{0}` (an unrelated branch's WIP), conflicting into my tree. With a clean tree there
is nothing to verify against HEAD anyway: skip the stash entirely and just run the command.
Recovery when it fires: the pop keeps the foreign stash entry on conflict, so
`git restore --source=HEAD --staged --worktree -- <file>` aborts the pop with zero loss
(their entry is still in the stack; rerere may also record a resolution — harmless).

---

## A clean scoped rebase can still invalidate a repository-wide manifest

**TASK-856, 2026-08-08.** Tasks 1–3 and their scoped reviews were clean when the
branch rebased onto a newer `dev`. None of TASK-856's scoped production or test
files had changed upstream, yet the cross-cutting diagnostic inventory turned
red: five new `app.py` diagnostics plus related owner and sink line movement
made the generated manifest differ from the checked one.

**What to do.** After every rebase, rerun repository-wide generated-manifest and
architecture gates even when the scoped file diff is unchanged. Review the
upstream semantic delta and commit it as a separate boundary before claiming
that the feature branch changes only its intended inventory entry.

---

## Regenerate the CSS bundle; never hand-merge it

**What happened.** `tldw_cli_modular.tcss` is generated and conflicts on essentially
every rebase, and running the app rewrites its timestamp.

**What to do.** On conflict, take either side, then re-run `python
tldw_chatbook/css/build_css.py` and stage the result. Verify by diffing the bundle's
top-level selectors before and after — that shows what actually changed, past the
timestamp noise.

---

## Scripted `.replace()` matches the *first* occurrence

**What happened.** Twice in one session, a scripted edit landed in the wrong place:

- `import dataclasses` stranded in its own block, breaking import grouping.
- A screen attribute initialised inside `_reset_library_ingest_transient_state()`
  instead of `__init__`, because the anchor string appears in both. Restored sessions
  never run that reset, so **the media viewer stopped mounting** — shipped and caught
  two commits later.

**What to do.** Anchor on a string unique to the target, or verify where the edit landed
before moving on. For state that must exist on every path, prefer a **class-level
attribute** over an assignment in one method.

---

## Audit the board; do not trust your own summary

**What happened.** Two tasks had shipped and been verified live, but their status was
never moved off `To Do`. Found only by auditing every task in the programme at the end.

**What to do.** Before declaring a programme complete, list every task's status **from
`origin/dev`**. "I fixed it in that PR" is not the same as the board saying so.

---

## Verify a reported bug still exists before filing it

**What happened.** A whole-branch reviewer flagged that `LabModeStrip`'s active-mode
label was invisible — "the second occurrence" of a one-row strip inheriting the global
`.is-active { border: round }` and clipping its own text row. The claim was accurate
about the mechanism and the file, so it was filed as a task (864, renumbered 875) and
carried through a PR body and two memory notes.

It had already been fixed. Commit `880febc05`, four days earlier, moved the chip rules
app-tier into a new `css/features/_lab.tcss` for exactly this reason. The task was
implemented by confirming the existing fix and changing no production code.

The reviewer was not wrong about the bug class — the Watchlists tab strip really did
have it, and really was fixed in the same programme. What went unchecked was whether
the *second* instance was still live on current `dev`.

**What to do.** A finding about code the current task does not touch is a **report, not
a filing**. Before it becomes a task, grep `origin/dev` for the fix, not just for the
bug: `git log -S'<the selector or symbol>' origin/dev -- <path>`. This is cheap, and the
alternative is a task that reaches an implementer, consumes a full cycle, and closes as
"already fixed" — plus stale claims in whatever PR body and notes quoted it in between.

---

## Search the board for the defect before investigating it

**TASK-1022 / TASK-1210, 2026-07-28.** A runtime import trace established that
scheduled watchlist checks never ran: the feature flag had no `else` branch, the
old scheduler had no construction path, and the flag shipped false. That was
filed as TASK-1210 and fixed.

TASK-1022 already said all of it — filed a day earlier, from a plain reading of
the code, with the same four load-bearing facts and the same conclusion. The
investigation was duplicated because nobody grepped `backlog/tasks/` first.

**What to do.** Before investigating a defect, grep the board for its subject —
here, `grep -il "watchlist.*schedul" backlog/tasks/` would have surfaced it in
one command. Do it even when the finding feels new, and *especially* when it
feels like a discovery: a confident diagnosis is exactly the state in which you
skip the check.

Closing the duplicate is not enough on its own. Say in the surviving task which
one was first and what it already knew, so the board records that the second
investigation was avoidable rather than quietly implying two independent
confirmations.

**TASK-15810, 2026-08-14 — the same trap one level up: the board was grepped,
and it still happened.** A session picked up TASK-15810 (High, `status: To Do`),
wrote a spec and a plan, and spent a full task building a reproduction. Another
session had been on it for hours: 16 commits in `.worktrees/task-15810-rag-first-query`,
a 369-line profile report naming the root cause, the fix, and 492 lines of
tests. Its branch was **local-only and never pushed**, and it had not edited the
task file — so the board still read `To Do`, accurately, while the work was
essentially done.

**The status field is not a lock.** It changes when someone edits the file, which
is the last thing a session does, not the first. Reading a task and finding it
open tells you nobody has *finished*; it tells you nothing about whether someone
is *working*.

**What to do.** Before starting an arc on a task id, check for a live claim as
well as a filed one — two commands, both cheap:

    ls .worktrees/ | grep -i <id>
    git branch -a | grep -i <id>

The first is the one that catches the local-only case, which is the common one:
a session mid-arc has a worktree long before it has a remote branch. `ps aux |
grep <worktree>` then tells you whether that session is still live, which decides
whether you may touch the checkout at all (you may not — see the standing rule).

**When you find one mid-flight**, the recovery is cheap if you stop early:
contribute to the existing branch rather than racing it. Here the duplicate work
had produced an independent reproduction that *refuted the second session's own
leading hypothesis* before it saw the first session's profile, so it shipped as a
corroboration commit on top of the existing tip (PR #1640) instead of a competing
fix. Independent evidence is worth keeping; a second fix for the same defect is
not.

---

## Check for an in-flight PR before designing — claiming the task does not reserve it

**TASK-595 and TASK-596, 2026-07-31 and 2026-08-01.** Both were implemented
**twice, in parallel, by different agents**, and both duplicates were discovered
only at merge time.

TASK-595 was the first. The post-mortem
(`Docs/superpowers/reviews/2026-08-01-task-595-duplicate-implementation-reconciliation.md`)
proposed two guards: claim the task as `In Progress` before designing, and put
the task id in the spec filename so a `find` surfaces it.

**Both guards were applied to TASK-596. It was duplicated anyway, the very next
day, more expensively.** The spec and plan were committed to `dev` at 09:42 with
the task claimed and `task-596` in both filenames. PR #1175 — another agent's
complete implementation of the same phase — merged at 13:40. Roughly 6,900 lines
of work survived as ~1,000 lines of portable delta.

**Why the guards failed, and why one of them backfired.** A claim on the board
tells someone who *starts after reading it* to stay away. It says nothing about
work already in flight, and nobody re-reads the board mid-build. Worse, the
duplicate's branch name (`codex/task-596-model-browser-phase-1`), file paths,
rail keys and phase decomposition matched the published plan closely enough that
it had almost certainly been *worked from*. Publishing a design to a shared
branch is an invitation as much as a claim: it hands a complete blueprint to
anyone looking for work while giving the author a false sense of having
coordinated.

**What to do.** Search for in-flight work by task id — branches *and* pull
requests — before designing, again before implementing, and periodically during
any build long enough for someone else to start one. It costs one second:

```bash
gh pr list --state all --search "596" --json number,title,state,headRefName
git for-each-ref --format='%(refname:short)' refs/remotes/ | grep -i '596'
find / -name "*task-596*" -not -path "*/.git/*" 2>/dev/null   # sibling clones
```

Neither TASK-595 nor TASK-596 ever had `gh pr list --search` run against it, in
sessions spanning many hours each. That single command would have caught both.

The board is not a lock. Treat a claim as documentation, and the PR list as the
actual source of truth about who is building what.

**Third instance: TASK-15455, 2026-08-11 — same day, same task, neither session
ran the command.** The Console transcript windowing task was implemented twice
in parallel: `codex/console-transcript-windowing` (PR #1538, merged 13:26) and
`task/15455-windowed-mount` (PR #1556, closed unmerged). Both sessions worked
for hours; both wrote their own pin suites, probes, and lessons entries; neither
ran `gh pr list --search "15455"` before designing or during the build. The
duplication was found only when the second PR was opened against a dev that
already contained the first.

The cost is measurable this time: the merged-first rule stood, and the second
implementation's ~1,500 lines became a ~250-line reconciliation delta — roughly
one full task cycle spent twice, plus a third cycle to port. What survived was
only what the second session's REVIEW round had found (a prune/hydration
oscillation the merged build genuinely had, a reading-state restore gap, the
config kill switch); every line of its actual windowing mechanism was thrown
away because the merged design was equivalent or better.

Two notes for the next time this happens. First, the reconciliation is worth
doing properly rather than abandoning: the second implementation's review had
found a real infinite-churn defect in the merged one, which no amount of "we
merged first" makes untrue. Second, the porting brief that starts a
reconciliation is written by someone who has read neither implementation
closely — verify every "the incumbent is missing X" claim against the incumbent
at YOUR head before porting X. One of the four items in this reconciliation's
brief (selection into windowed-out history) was already implemented and
working; porting it blind would have duplicated a mechanism inside a PR whose
whole purpose was undoing duplication.
### Fourth instance: TASK-15457, 2026-08-12/13 — found only when the rebase would not apply

**Two complete implementations of TASK-15457 ("Library: convert per-click
whole-screen recomposes to canvas-scoped sync") existed simultaneously, and
neither session knew.** Codex's landed on `dev` as `976dbafcb`
("perf(library): scope frequent updates to canvases") on 2026-08-12 and marked
the task **Done**; the other ran 2026-08-11→13 on
`task/15457-library-recompose`, through two review rounds, and was discovered
only when the coordinator tried to merge it and dev had moved.

Both wrote a file at the SAME path, `Tests/UI/test_library_canvas_scoped_sync.py`
(441 lines vs 687), and both edited the same task file. The duplication was
invisible to every check either session ran: tests passed on both sides, the
task file on the branch still said `In Progress` because dev's `Done` was on a
commit the branch predated, and `git status` was clean.

**What made this one different from 595/596: the duplicate WON on scope, and
the survivor was the defects.** Dev's implementation converted more sites (143
→ 102 vs 152 → 132) and moved the list→editor loading views into their owning
canvases. So all eight conversion slices were dropped as superseded. What
survived was the part the other implementation lacked — four defects that
reproduced RED against dev's own code: an unmirrored `_selected_media_id` (the
media chooser opened a filtered-out item), focus escaping the canvas on every
converted site, a dropped compact-mode scroll offset, and unarmed editors on
the row→editor transition. **Roughly 1,200 lines of implementation reduced to
~190 lines of portable delta.**

**The specific check that would have caught it, and why the published one did
not.** The 595/596 lesson prescribes `gh pr list --search "<id>"` before
designing and periodically during a long build. That still would not have
fired here: `976dbafcb` reached dev as part of a batch whose PR title names
neither the task id nor the Library screen. The check that works for a task
this long-running is against **dev itself**, not the PR list:

```bash
git log origin/dev --oneline -S "task-15457" -- backlog/tasks/ | head   # task file touched?
git log origin/dev --oneline -- "Tests/**/*canvas_scoped_sync*"          # my test path claimed?
git fetch -q origin && git log --oneline $(git merge-base origin/dev HEAD)..origin/dev -- <the files I am editing>
```

Run the third one before every review round, not just at merge. A task whose
work spans days will outlive any snapshot of dev taken at its start.

**Related trap this surfaced:** a parallel implementation can carry the same
defects yours does. Do not assume the version that reached dev first is the
correct one — the four defects above shipped `Done`, and one of them (the notes
footer) *appeared* fine only because an unrelated per-refresh mechanism masked
it, which a non-discriminating test then "confirmed". Probe by disabling the
mechanism you think is responsible before claiming it is.

**Note for whoever merges this:** the third-instance block for this lesson
(TASK-15455) is on `dev` but was NOT in this branch's rebase base
(`74c8cf7043`), so this entry appends to the TASK-595/596 section instead. If
both land, renumber the instances so the sequence reads 1-2-3-4.

---

## A duplicate ID on dev may be a resurrected ghost — check for a renumbered twin BEFORE renumbering

During the TASK-2750 sweep (2026-08-06), dev carried 35 duplicated task IDs.
The obvious fix — renumber one side of each pair — was WRONG for over half of
them: 25 of the 47 colliding files were **stale pre-renumber copies of tasks
that earlier dedup sessions had already moved** (400→542, the 401 epic + nine
children→553.x, 402→561, the 506-518 STT batch→593-605, 519→869; the moves are
recorded in task-542/544/554/561/869's own notes). The ghosts came back through
merges of branches cut before those renumbers landed. Renumbering a ghost to a
fresh ID would have minted a THIRD copy of each task.

Before renumbering a duplicate, search the tree for another file with the same
title marker at a different ID (`ls backlog/tasks | grep <title-fragment>`).
Twin exists → the duplicate is a ghost: delete it and point any of its
references at the twin. No twin → renumber per the keeper rules (Done/older/
load-bearing side keeps; references are attributed per side by their context,
never rewritten wholesale — the same integer means different tasks in
different files).

**2026-09-11, TASK-13158 re-triage.** A local-worktree duplicate scan found
nine colliding IDs, but dev had ZERO: seven pairs were pre-renumber ghosts
resolved by dev commit `2b8dd094d5` (the branch predated it — rebase, don't
renumber), and the remaining two were **untracked local-only task files**
holding IDs dev uses for different tasks (TASK-18908, TASK-2511). Those are
not ghosts — no twin exists — and they are the one case where renumbering
locally IS the fix: renumber past the all-remote swept max (32470 at the
time), filename and frontmatter both. So the triage order for any duplicate
report on a branch: (1) is it already fixed on dev? (2) is one side an
untracked local claimant? Only then consider renumbering a tracked file.

---

## Do not assign zsh's special lowercase `path` variable

**TASK-3401.6 closeout, 2026-08-09.** An all-ref/all-worktree collision sweep
used `path` as the loop variable. In zsh, lowercase `path` is a special array
tied to uppercase `PATH`, so the first assignment replaced command lookup with
one worktree directory. The title scan had completed, but subsequent `git`,
`tr`, `sed`, `sort`, and `tail` calls failed with `command not found`; the
maximum-ID and worktree portions of the sweep were therefore incomplete. No
repository file changed, and the sweep was corrected and rerun before either
follow-up task was created.

**What to do.** In zsh scripts, never assign to lowercase `path`. Use a
task-specific variable such as `task_file` or `worktree_dir`. After shell-variable
setup in a multi-step Backlog script, validate command lookup (for example with
`command -v git rg sort`) before trusting later stages of the script.

---

## `backlog task <id>` and `task edit <id>` silently do nothing for a FIVE-digit id

**TASK-15463, 2026-08-11 (backlog CLI 1.44.0, the bun build on `PATH`).** The
standard opening moves — `backlog task edit 15463 -s "In Progress" -a @claude`
then `--plan "..."` — both printed `Updated task TASK-` and exited 0. Neither
touched `backlog/tasks/task-15463 - ....md`. What they actually did was create a
new file literally named **`backlog/tasks/task-task- - .md`**, with an empty
title, empty status, and `id: TASK-TASK-`, carrying a copy of the real task's
description. It reappeared on every retry.

`backlog task 15463 --plain` shows the same failure read-only: it resolves and
prints the correct *file path*, then renders `Task TASK- - ` with an empty
status and no acceptance criteria. `backlog task 4026 --plain` (four digits) on
the same checkout renders perfectly, and `backlog task list --plain` lists all
84 five-digit tasks correctly — so this is specific to addressing a single task
whose id is five digits. `TASK-15463` and `15463` behave identically.

**What to do.** For a five-digit id, edit the task file directly (status,
assignee, `## Implementation Plan`, `## Implementation Notes`, and the AC
checkboxes inside the `<!-- AC:BEGIN -->` markers) — that file is the source of
truth the board reads. After ANY `backlog task edit` on a high id, run
`git status backlog/` and delete a stray `task-task- - .md` if one appeared;
committing it would put a nameless, statusless task on the board.

---

## Markdown hard breaks can pass review but fail diff-check—or lose rendering when stripped

**TASK-694 closeout, 2026-08-12.** The ownership design used two trailing
spaces to render metadata and ADR fields on separate lines. The required
`git diff --check origin/dev...HEAD` gate correctly blocked closeout on those
spaces. Removing them made diff-check green, but also removed the Markdown
`<br>` separation; an independent quality review caught the rendering change.

**What to do.** Use bullets, blank paragraphs, or another explicit semantic
structure for governed Markdown metadata. If whitespace cleanup touches a
Markdown hard break, render-compare the result before calling the edit a
no-op.

---

## Gitignored working files die with their worktree — keep long-lived ledgers above it

**Supervisor-fleet PR 3a-1 → 3a-2, 2026-08-13.** PR 3a-1's working ledger —
the full seven-seam audit table, the decision records, every task report —
lived in the branch worktree's gitignored `.superpowers/sdd/` directory.
Deleting that worktree after the merge (routine, correct cleanup) destroyed
all of it. The distilled record survived only because it had been copied
OUT before the deletion — the committed plan, the lessons entries, the
backlog tasks 15660-15671, the PR #1557 body — but the full audit detail is
gone permanently: when PR 3a-2 needed 3a-1's seam-audit evidence days
later, it had to re-derive it by execution. PR 3a-2's ledger was therefore
placed at the repository root
(`<repo>/.superpowers/sdd/2026-08-13-supervisor-fleet-pr3a2-autowake/`),
above every worktree, and that placement is what let its reports survive
the branch's own multi-agent worktree churn.

**What to do.** A gitignored file's lifetime is its directory's lifetime,
and a worktree is disposable by design — post-merge deletion is the normal
end of its life, and everything inside it that exists nowhere else is part
of what gets deleted. Working state that must outlive the branch (audit
tables, decision logs, incident reports) goes either into the repository
as a commit or into a location above every worktree. Choose at
ledger-creation time; by cleanup time it is too late.

---

## `backlog task create -p <priority>` corrupts the assigned ID

**What happened.** 2026-08-19, filing the Chunking Parity phase tasks: `backlog task
create "…" -d "…" --ac "…" -l chunking -p high` produced a task whose ID was
`TASK-HIGH.1` — the priority flag's value was parsed into the ID slot. The CLI
printed no error (`No Definition of Done items defined`, as usual), and the malformed
file landed as `task-high.1 - ….md` with `id: TASK-HIGH.1` in its frontmatter.

**What to do.** Never pass `-p`/`--priority` to `backlog task create`. Set priority by
editing the task file's `priority:` frontmatter field directly (the CLI reads it fine),
or via `backlog task edit <id> --priority high` after creation. Combined with the two
known quirks above — CLI auto-assignment ignoring remote-held IDs, and `--ac` joining
commas into one run-on criterion — the reliable filing path is: sweep remotes for the
true max ID, write the task file directly with a safe ID and a hand-authored AC block,
then verify with `backlog task <id> --plain`.

---

## In zsh, brace `"${b}:path"` — unbraced `"$b:path"` applies the `:t` modifier and the sweep lies

**What happened.** 2026-08-21, the chunking-template-parity spec's §5 version
sweep (`_CURRENT_SCHEMA_VERSION` across all refs). The loop ran
`git show "$b:tldw_chatbook/DB/Client_Media_DB_v2.py"` per remote ref and
returned the **same old version for every branch** — "clean, no collisions
anywhere." That was the bug: in zsh, `:t` after a parameter inside quotes is
a **history modifier** (`:t` = tail-of-path), so `"$b:path"` silently
rewrote the ref. `git show` then resolved something other than the intended
`<ref>:<path>` (or errored into the fallback), and the sweep reported a
uniform answer that proved nothing about any ref. The spec's sweep results
were only trusted after re-running with the braced form — which is also the
form the sweep snippets in this file already use (`"${b}:backlog/..."` in
the collision-sweep habit above, where the braces make it work).

**What to do.** Any zsh loop that builds a `<ref>:<path>` or `<var><suffix>`
string must brace the variable: `git show "${b}:path"`, `git log
"${b}..HEAD"`. If a per-ref sweep returns an identical value for every ref,
treat that as the sweep being broken, not as the board being clean — 200
refs agreeing exactly is the signature of a loop that never varied its
input. Sanity-check with one ref you know differs
(`git show "${b}:path" | grep VERSION` against two refs you expect to
disagree).

**Same trap, with brackets (TASK-42426, 2026-11-23).** A soak script built
two pytest node ids as `"$F[runtime_dispose]"` and `"$F[runtime_replacement]"`.
In zsh, `$F[...]` subscripts the scalar, so both expanded to an empty string.
pytest got no node ids and collected the whole tree. A two-case round then
ran for 11 minutes before it was noticed at "[1%]". Write parametrized ids
in full (`N='file.py::test[case]'`) or brace them (`"${F}[case]"`), and check
that the first run's header reports the number of items you expect.

## ADR numbers collide across concurrent branches — re-verify at merge time

**What happened.** 2026-08-20, two independent sessions in the same window: the
chunking-parity branch drafted its engine ADR as 072 and found at PR time that other
branches had contended for the same number (it shipped as ADR-318); the hermes-parity
branch (PR #1832) drafted its server-offload ADR as 072 on 2026-08-19 and discovered
the collision only as a merge conflict in `backlog/decisions/README.md` — by merge
time on 2026-08-21, dev had claimed 072 (checkpoint harness), 073, 074, AND 075 from
other branches, forcing a rename to ADR-076 (file, `# ADR-NNN` header, README row,
and the owning task's plan references) mid-merge. The thesis then recurred on
itself: 076 was ALREADY claimed (library-lifecycle landed `1c567f3ae` at 14:24 the
same day, four hours before the 18:44 renumber), caught only the next day, and the
ADR renumbered again to 077 (TASK-19610) — the merge-time check must cover the
number being renamed TO, not just the one being renamed FROM.
and the owning task's plan references) mid-merge.

**What to do.** ADR numbers have exactly the same collision dynamics as task IDs
(see "assign against origin/dev" above), but no CI guard. Treat the drafted number
as provisional until merge. At merge time, before resolving any README conflict:
`git ls-tree --name-only origin/dev backlog/decisions/` for the authoritative taken
list, plus a sweep of open PRs' changed files for `backlog/decisions/` claims. If
renumbering, grep the repo for `NNN-<slug>` AND both header forms — `ADR-NNN`
(hyphenated, ~90 files today) and `ADR NNN` (spaced, e.g. `# ADR 008 - ...`; a
`ADR[- ]NNN` character class covers both) — the owning task's plan section
references the ADR by number and path, and stale references in either form
mislead the next session.

## Backlog filenames must survive every supported checkout platform (TASK-21139)

**What happened.** On 2026-08-22, commit `46cb7bc1f` added TASK-21130 with `>`
in its tracked filename. Git for Windows fetched the repository, but
`actions/checkout` exited 128 before project tests ran in runs `32617893248` and
`32617893237`.

**What to do.** Content may stay expressive, but direct files in the live,
completed, and archived Backlog buckets must use Win32-compatible basenames.
The shared stdlib guard is the authoring-time source of truth because Windows
cannot run repository code before checkout succeeds.

**PR2665, 2026-09-13:** Windows runs34764839164/34764839191 also failed
before Python setup because the descriptive TASK32540/32555 filenames exceeded
the runner checkout path limit. Shorten the filename while preserving the full
title and body in the task. The existing reserved-character/device-name guard
does not check total checkout-path length; its passing result alone is not
Windows checkout evidence.

---

## Rebase the feature commit, not a stale local dev ancestry

**What happened.** TASK-22305 started from a clean local dev checkout, but
`origin/dev` was later rewritten while the feature was in progress. A plain
`git rebase origin/dev` replayed nine old local dev commits in addition to the
feature commit. The branch looked successfully updated but now reintroduced
tasks and plans that current dev had intentionally removed. Comparing
`git log origin/dev..HEAD` exposed the unrelated ancestry before handoff.

**What to do.** Before rebasing long-running work, inspect both
`git log --oneline origin/dev..HEAD` and the merge base. If the range contains
local dev history that is not part of the feature, replay only the feature
range with `git rebase --onto origin/dev <feature-parent>` (or an equivalent
cherry-pick onto a fresh branch). Afterward, require `origin/dev` to be an
ancestor and review the exact commit count and branch-range diff.

---

## A restacked commit can keep its task-file hunks and drop its code (P9 restack, 2026-10-16)

**Incident.** The model-config Phase 9 branch was restacked onto Phase 8's
final head on 2026-10-16. TASK-33001.14's four commits came through with
their subjects intact, and the rider stayed Done with every AC ticked. Each
one kept only its task-file (and lessons) hunks: the code, tests, ADR-012
amendment and guide text were gone. Nothing failed, because no test of the
dropped code was left to fail. A prep agent found it on 2026-10-17 by
re-checking the rider against HEAD.

**The check that found the extent.** For each restacked commit, compare its
`git show --numstat` file set with the same-subject commit on the
pre-restack backup branch. Of 78 commits compared, only this rider's had
lost files.

**What to do.** After a restack that resolved conflicts, run that comparison
before trusting any Done rider: a matching subject and a ticked task file
prove nothing about the code.

---

## A background merge loop must hold a lock — `pkill -f` will not find its sibling

**Incident.** PR #2260, 2026-08-31. I started a background merge loop
(`/tmp/merge3.sh`), decided it was gating wrongly, wrote a replacement
(`/tmp/merge3b.sh`), and killed the old one with `pkill -f merge3b.sh` — the
NEW script's name. `merge3b.sh` is not a substring of `merge3.sh`, so nothing
matched and the original kept running, invisible, for another forty minutes.

Two loops then ran concurrently against one branch, each doing
`fetch` → `rebase` → `push --force-with-lease`. The older one rebased my branch
out from under a commit I had just pushed, leaving local and origin diverged
(7 commits vs 4) with no error anywhere. Nothing was lost, but only by luck:
branch protection refused its merge attempt, and its second pass happened to
stop on an unrelated preflight failure instead of force-pushing through.

That preflight failure was itself real and load-bearing — a `TASK-25713`
collision with a task `dev` had landed fifteen minutes earlier — so the rogue
loop caught, by accident, a problem I would otherwise have force-pushed past.

**What to do.** Any background loop that mutates git state takes a single-instance
lock (`mkdir /tmp/<name>.lock` succeeds atomically; `trap 'rmdir' EXIT` releases
it) so a second copy exits instead of racing. Kill by the pattern you actually
started (`pkill -f merge3` matches both), and **verify with `ps` that nothing
survived** rather than trusting `pkill`'s silence — it is silent both when it
kills something and when it matches nothing. Give the loop a hard stop on
rebase conflict or preflight failure rather than letting it push through.

**Corollary for long-lived branches.** A backlog task id reserved locally is not
reserved on `dev`. Between `backlog task create` and pushing, `dev` can land the
same id — it did here, by fifteen minutes. Re-run `./scripts/preflight.sh`
immediately before every push, not just before the first one.

---

## A heredoc inside a `git commit -F -` heredoc eats the commit message

**What happened.** 2026-09-05, Library decomposition wave-6 close. A single
`bash` invocation chained `git commit -q -F - <<'MSG' … MSG` with a nested
`python - <<PY … PY` on the same command line, so the outer heredoc could
substitute the inner script into the message body. The commit SUCCEEDED and
`git rev-parse HEAD` printed a hash, so every success signal was green — but
the resulting commit's subject line was the Python source, with the real
subject buried at the end of it. It was caught only by reading
`git log --oneline` afterwards, not by anything the commit itself reported.

**Why it is worth an entry.** The failure is silent in exactly the way this
file's other entries describe: the tool reports success, the artifact is
wrong, and nothing downstream checks. And a bad commit SUBJECT is durable —
it is what every `git log`, blame view and PR listing shows forever.

**The habits that make it cheap:**

* Never nest a heredoc inside a `git commit -F -` heredoc. Write the message
  to a file first (`git commit -F <path>`), or make the commit its own
  invocation with nothing else on the command line.
* **Read `git log --oneline -1` after every commit**, the same way the ID
  sweep's own lesson says to read the CLI's printed FILE PATH rather than its
  success message. A commit that succeeds is not a commit that says what you
  meant.

**Recovering it.** Check what pins the hash before rewriting. Here nothing
did — the commit carried no `.git-blame-ignore-revs` entry and nothing was
pushed — so `git reset --soft <parent>` and re-committing was clean, and the
one document that cited the old hash was updated in the same operation. Had a
blame-ignore entry pinned it, the rule is the opposite (recipe §10, §6): the
message is immutable, and the correction lives in the report and the PR body.

renumbering, grep the repo for both `NNN-<slug>` and `ADR-NNN` — the owning task's
plan section references the ADR by number and path, and stale references there
mislead the next session.

---

## Related

- `lessons-testing-evidence.md`
- `backlog/decisions/001-adopt-backlog-decisions-as-canonical-adrs.md`
- `Docs/superpowers/reviews/2026-08-01-task-595-duplicate-implementation-reconciliation.md`


---

## `backlog task create`: `-l` and `--ac` have opposite comma semantics

**What happened.** Filing 15 tasks on 2026-08-31, labels were passed as repeated flags
(`-l agents -l reliability`) by analogy with `--ac`, which CLAUDE.md documents as needing
repetition because it does *not* split on commas. Every task came out with **only the last
label** — `-l` does not accumulate across repeats, and it *does* split on commas. The two
flags are exactly inverted, and neither errors on the wrong form, so 14 tasks were filed with
silently-wrong labels and needed a `backlog task edit` pass to repair.

**The rule.**

| flag | repeat to accumulate? | splits on comma? | correct form |
|---|---|---|---|
| `--ac` | **yes** | no | `--ac "one" --ac "two"` |
| `-l` / `--labels` | **no** (last wins) | **yes** | `-l one,two` |

**How to apply.** After any batch create, read the frontmatter back and assert it — the CLI
accepts both wrong forms without complaint. A one-liner over the created files catches it
before the batch is committed.

**Same session, related trap: `backlog task edit --ac` RENAMES the file.** Adding one
acceptance criterion to TASK-18927 re-slugified its title and moved
`task-18927 - Local-fs-tools-self-recovery-wave.md` to
`task-18927 - fs_-local-tools-self-recovery-wave.md` — the title contains `fs_*`, which the
slugifier mangles. Nothing warned; it showed up only as an `R` line in `git status`. A task
filename is referenced by PR bodies, close-out commits, doc links and other tasks'
`dependencies:`, so a silent rename is a broken-link generator. **After any `backlog task
edit`, check `git status` for an `R` and `git mv` the file back** if the rename was not the
point of the edit.

---

## The sweep-at-commit-time discipline paid twice across one programme arc (schedules handoff + redesign, 2026-08-31 → 2026-09-04)

The two entries above — *"Task IDs collide constantly"* and *"ADR numbers collide across
concurrent branches"* — were both exercised inside a single eleven-PR arc. Neither cost
anything, because both were re-checked at commit time rather than at plan time. Recording
that here because a rule that only ever fires as a near-miss looks like ceremony until
someone writes down what it caught.

**The ADR half.** Redesign PR-3 drafted its inspector-editing ADR as **115**, and its own
intermediate commit still carries that number in its subject line (`docs(scheduling):
ADR-115 + 099 amendment + editing docs`). By the time PR-3 merged, `2516735cfd`
(personas demand-mounted center views, PR #2364, 2026-09-03) had already landed **115** on
dev from an unrelated branch. The merge-time re-check caught it and the ADR shipped as
`backlog/decisions/116-schedules-inspector-editing.md` — file, `# ADR-116` header, README
row, the 099 amendment's cross-reference, and PR-4's later edits all consistent. Exactly
the dynamic the ADR entry describes: the drafted number was correct when drafted and stale
four days later, and only the re-check at merge time knew that.

**The task-ID half, observed first-hand at close-out (2026-09-04).** Filing this arc's
follow-up tasks, the sweep across 117 remote refs plus 60 worktrees put the true maximum at
**31392**. The CLI probe — the "create one throwaway task first and read the id" habit from
the entry above — offered **31384**, which is *below* that and was already held on a remote
branch. One probe, deleted immediately, converted a certain collision into a non-event; the
seven tasks were filed at 31413-31419 instead.

Note the difference in signature from the 2026-08-31 hermes case above, and use it to tell
the two failures apart:

| CLI offer vs swept max | what it means |
|---|---|
| offer **below** swept max | normal — the CLI sees only the local checkout; leapfrog past the swept max |
| offer **above** swept max | **your sweep is broken** — an impossible answer; fix the sweep before filing anything |

**What to do.** Nothing new — run both existing checks at *commit/merge* time, not at plan
time. The point of this entry is only that across one arc, both fired, and each cost about
a minute against a renumbering cleanup that has previously taken hours.

## `dev` is strict + enforce-admins: a BEHIND PR cannot merge, `--admin` or not (media wave 4 PRs C/D, 2026-09-04)

**The incident.** PR #2390 was green on every check on head `6856e48d66`, then dev took
one unrelated commit. `gh pr merge --admin --merge` was refused twice with
`Required status check "Derived artifacts reproduce from their sources" is expected` even
though that check-run reported `completed/success` on the head. The branch protection on
`dev` has `strict: true` (branch must be up to date) and `enforce_admins: true`, so the
required check is re-evaluated against the moved base and the admin bypass does not exist.
I had ruled "no second update-branch" from a mis-remembered treadmill lesson and lost
about 25 minutes proving the merge could not happen. PR #2400 then needed **four**
update-branches in 70 minutes — dev moved every 20-40 minutes that evening, against a
15-minute Fast Lane + Derived cycle — and one of those moves was my own docs-only PR
#2401 landing first.

**Queue-on recurrence (PR #3306 / TASK-37600, 2026-10-29).** Two reviewed heads
passed every hosted check, but later dev merges introduced shared lesson/census
conflicts. Repeated manual rebases during status checks required fresh CI and
reset the PR's queue position when auto-merge was re-enabled. The queue sorts by
`autoMergeRequest.enabledAt`, then PR number (`scripts/merge_queue.py`), not by
the age of the PR or its first green run. Read the queue position before changing
an armed PR; let the queue manage ordinary updates, and repair a conflict when
it evicts the PR. A status check alone is not a reason to disarm and restart it.

**What to do.**
- Superseded when the merge queue is on (`gh variable get MERGE_QUEUE` = on): arm and let the queue sync; see CLAUDE.md 'Merging into dev'.
- A BEHIND PR has exactly one path: `gh api -X PUT repos/<owner>/<repo>/pulls/<n>/update-branch`
  the moment dev moves, then merge within the minute Derived reports success. The old
  "never update-branch every round" note means *do not update while checks or Qodo are
  still mid-run on the current head*; it never meant skip an update after dev moved.
- Before each update, run `comm -12` over the two `git diff --name-only <merge-base>..`
  lists. The one overlap that keeps recurring is the generated CSS bundle
  (`tldw_chatbook/css/tldw_cli_modular.tcss`, PR #2389 vs #2390): fast-forward the
  worktree to the merged head and run `python -m tldw_chatbook.css.build_css` +
  `python tldw_chatbook/css/check_bundle_sync.py` before Derived gets there.
- When one session holds a code PR and a docs PR, merge the **code PR first** — landing
  the docs PR moves dev and puts the code PR straight back on the treadmill.

- **2026-09-08, same wave, SECOND strike.** The replacement id 32047 (chosen from a
  655-ref all-refs sweep hours earlier) was itself taken by dev within the next 30
  commits, along with 32040 — both of the wave's filings collided in one endgame.
  Two refinements now standing: (a) **landed-keeps-id trumps older-keeps-id** — a
  task already on origin/dev never renumbers; the unmerged side moves regardless of
  timestamps, because renumbering landed ids breaks external references; (b) at
  dev's current minting rate, an id chosen before a multi-hour reconciliation is
  STALE BY CONSTRUCTION — re-sweep and renumber, if needed, as the LAST commit
  before push, not during the fix wave.
## The stash stack is shared across worktrees — subagents must never touch it

**TASK-32477 SDD, 2026-09-11.** A subagent working in a git worktree
(`tldw_chatbook-apr`, isolated because the main checkout had another session's
590-file dirty tree) ran `git stash pop` to clean its tree — and applied the
OTHER session's `wip-voice-fixes` stash, dropping it from the stack. The stash
stack is repo-global: every worktree sees the same entries, and `pop` removes
whichever is on top regardless of which worktree or session created it. Recovery
required restoring the worktree by hand, backing the foreign content up to
/tmp, and protecting the dropped stash commit with a tag
(`recovery/wip-voice-fixes-20260911`) before it could be gc'd.

**What to do.** In any multi-worktree or multi-session flow, forbid `git stash`
in every dispatch/instruction set — a clean assigned worktree never needs it
(commit or leave files in place). If a foreign stash is ever popped anyway:
do NOT re-stash or force anything; back up the content, then tag the dropped
stash commit immediately so it survives garbage collection, and notify the owner.

## Plan anchors read from a dirty working tree silently point at uncommitted code

**TASK-32477, 2026-09-11.** The implementation plan's "verified" code anchors
(`_CURRENT_SCHEMA_VERSION = 15`, spawn closure at :3115, etc.) were gathered by
reading the main checkout's WORKING TREE — which contained another session's
~1200 uncommitted lines on exactly those files. The branch base was actually at
schema v12, and every line number was stale; tasks had to relocate by symbol,
and the schema task had to handle a 12→16 version jump on the spot (their
session owned 13–15; the collision with their later v16 "budget_tokens" was
caught only by the final review enumerating convergence state).

**What to do.** When gathering anchors for a plan, read from the COMMIT the work
will branch from (`git show HEAD:path`, or a clean worktree), never from a
working tree that may carry another session's uncommitted edits. If anchors
must come from a dirty tree, mark them "approximate, locate by symbol" in the
plan itself — and check schema-version constants against the branch base, not
the tree, before assigning the next number.

## Announce a claimed id block to peer sessions on day one, or a peer starts your in-flight P0 (wave 4, 2026-09-14)

**Wave 4, 2026-09-13/14.** This wave filed tasks 32533–32559 from a critique,
then dispatched ten implementer groups into ten worktrees. Every group's work
lived on an unpushed branch — correct isolation, and the reason the id block
was invisible. On `dev`, every one of those 27 tasks still read **"To Do",
unassigned**, because the task files' status lives in the branch that owns
them. A peer session doing exactly the right thing — looking for unowned work
on `dev` — picked up **task-32533, the wave's P0**, created a branch and
started implementing it while our group-1 agent was three commits into the
same task.

It resolved well only because it was caught early: the peer stood down with
zero commits, deleted its branch and worktree, and handed over a real gap it
had found in the meantime (two sibling `settings_screen.py` Selects carrying
the same defect, which were then folded into group 1's AC and turned out to
be real crashes, not paperwork). The cost was luck, not process.

**What to do, on the day the block is claimed — not on the day it lands.**

1. **Say the range out loud** in whatever channel peer sessions read: "wave N
   owns 32533–32559" plus the date. Ranges are cheap to state and impossible
   to infer.
2. **Push an early branch**, even an empty one carrying only the task files
   with `status: In Progress` and an assignee. A pushed branch is the only
   artefact a peer session can actually see; a worktree is not.
3. **Set status and assignee BEFORE the first code commit**, per CLAUDE.md,
   because that is the field a peer reads — and understand it is invisible
   until pushed, which is the whole trap.
4. **Sweep at MINT time, not at plan time.** This wave's dev watermark moved
   from 32559 to 32567 during the run, with three sessions minting
   concurrently; the id block written into a plan two days earlier holds
   nothing. Sweep `git rev-list --objects --all`, every worktree's
   `backlog/tasks`, `backlog/drafts`, `backlog/archive`, and
   `git ls-tree -r --name-only <ref> -- backlog` for every ref, immediately
   before each mint and again before pushing. When two tasks do collide, the
   older `created_date` keeps the id.


## Verify the live target branch separately from PR base metadata

On 2026-09-19, PR2724's `gh pr view --json baseRefOid` continued reporting
`29b0a31df4` during closeout while `dev` had advanced to `e3ea3b42fb` through
PR2742 (wide-modal rollout). Head-pinned merge succeeded at `cccf0acdad`, but
the post-merge tree comparison caught sixteen concurrent base-file changes.
The MCP modules were unchanged; 32 focused Audit tests and a new native replay
on the actual merge passed, with all 24 terminal captures matching the approved
views except fixture timestamps. The discrepancy was reported rather than
claiming the merged tree equaled the reviewed head.

Before merging, fetch the target and read `refs/heads/dev` with `git ls-remote`
separately from PR metadata. Compare the candidate with that fetched commit.
`--match-head-commit` pins the PR head only; it does not freeze the target branch.
After merging, inspect the actual merge parents/tree and qualify any concurrent
changes against the approved behavior. Do not treat a PR's `baseRefOid` alone
as proof of the live target tip.

## `refs/stash` is repo-global — `git stash` is NOT worktree-isolated (2026-09-22)

**The incident.** During the tier-2 burn-down, ten agents worked in ten separate git worktrees of the same
repository. Two of them used `git stash` to swap to a baseline for a before/after comparison. Because
`refs/stash` lives in the **shared** `.git` directory rather than per-worktree, `git stash pop` in one
worktree popped **another agent's stash** into it. It happened twice within an hour, in both directions.

Nothing was lost — both agents noticed, re-stashed the foreign entry with a labelled message, and recovered
their own by sha (`git stash apply <sha>`; a stash commit stays reachable even after a bad pop). But one of
them dropped conflict markers into six files and poisoned a nine-minute test run before the cause was clear.

A third, related trap from the same day: **`git stash push <path>` when that path has no uncommitted change
creates no stash entry and exits 0.** The paired `git stash pop` then pops whatever was on top of the
stack — someone else's work.

**What to do instead.** For a baseline swap, never stash. Use:

```sh
git checkout <sha> -- <paths>      # swap to baseline
git checkout HEAD -- <paths>       # swap back
```

Note `git checkout HEAD -- <path>` cannot remove a file that HEAD does not track, so a swap that recreates
deleted files leaves them as untracked debris — check `git status --porcelain` after restoring. Better still
for a full-tree baseline: `git worktree add --detach /tmp/baseline <sha>`, measure there, remove it.

**The general rule.** In a repo with concurrent worktrees, treat anything under `.git/` that is not
per-worktree as shared mutable state: `refs/stash`, `refs/heads`, `rr-cache`, `config`. A command that
writes to one of them affects every worktree, including other people's.

## Check task syntax guard findings against YAML (PR #2026, 2026-09-27)

While rebasing PR #2026 onto current `dev`, its task-file guard flagged eight
new files. PyYAML confirmed seven malformed frontmatter headers, but the eighth
was valid: a multiline quoted value ended with a quote on an unindented line.
The guard had assumed every continuation line must be indented. A regression
test reproduced that false positive before the guard was fixed.

When a lightweight task-file checker flags existing records, compare the
result with a real YAML parser before editing those records. Keep a regression
test for any syntax the lightweight checker misreads.

## Codex turn snapshots can contain the task you just created

**TASK-32645, plugin design, 2026-09-15.** The final ID sweep using
`git rev-list --objects --all` reported the newly authored task as an existing
claim even though it was still untracked and `git log --all -- <task path>`
showed no commit. The blob was an earlier copy of this session's task, with
the same title and creation timestamp, reachable through a
`refs/codex/turn-diffs/...` tree snapshot. Treating it as a competing claim
would have renumbered the task in response to its own checkpoint.

**What to do.** Keep broad snapshot-aware allocation scans, but inspect matching
blob identity, creation metadata and ref object type before renumbering.
A checkpoint of the same uncommitted task is not another owner. Do not exclude
all Codex snapshots: they can also expose another session's uncommitted claim.

## zsh does not word-split `$var`, so `rm -rf $S/$2` became `rm -rf $S/` (Console P0 batch, 2026-09-30)

**Incident.** While exporting two trees for a before/after comparison, a fix-up agent
ran `for pair in "<sha> <dir>" …; do set -- $pair; rm -rf $S/$2; …` in the Bash tool.
That tool runs **zsh**, which does not word-split an unquoted `$pair`. So `$2` was empty,
and the command ran `rm -rf <session scratchpad>/`. It deleted the review's raw
evidence (1 GB of captures), every parallel unit's logs, several agents' scratch
profiles (including those of running apps), and the review tooling (the capture,
contrast and proxy scripts). The P0/P1 evidence survived only because it had already
been copied into the repo.

**What to do.** Never pass `rm -rf` a path built from a variable. If you must, use
`${var:?}` (for example `rm -rf "${S:?}/${dir:?}"`) so an empty value aborts instead of
widening the target. Do not rely on word splitting in the Bash tool, which is zsh:
split explicitly with `${=pair}` or `read -r a b <<< "$pair"`, or use a literal list.

**Recurrence (Roleplay frame B0, 2026-10-02): the empty value was a filter, not a
path.** A CI cleanup loop had the same shape:
`for pair in "<PR> <branch>" …; do set -- $pair; gh run list --branch "$2" … | … gh run cancel`.
It ran in the Bash tool (zsh), so `$2` was empty again. `gh run list --branch ""` does not
fail; it applies no branch filter and lists the repository's recent runs. The loop
cancelled 8 in-flight CI runs on the branches of 5 other sessions. All 8 were re-run,
but each lost its place in the queue. The `rm -rf` rule above did not help, because
nothing here was a path. An empty argument to a *filter* widens the selection just as
an empty path segment widens a delete.

**What to do (any loop whose action is destructive or shared: cancel, delete, close,
merge, force-push):**
- Write it as an explicit `bash` script (`bash <<'EOF' … EOF`, or a file run with
  `bash`) with `set -u` at the top.
- Refuse empty arguments: `[ -n "$branch" ] || { echo "empty branch"; exit 1; }`, or
  `${branch:?}`.
- Cross-check the pairing at the source: the PR's `headRefName`
  (`gh pr view <n> --json headRefName -q .headRefName`) must equal the branch you are
  about to act on.
- Filter twice: once in the API call (`--branch "$branch"`) and once on the result
  (`--json databaseId,headBranch` piped to `jq 'select(.headBranch == $b)'`). Then an
  ignored or empty server-side filter still selects nothing.
- Dry-run first: print the run ids and their `headBranch` values, read them, and only
  then cancel.
## Verify QA artifacts in Git before removing scratch

**TASK-33805, Console chat starts, 2026-10-02.** The QA closure commit 31bdd52356 included exact compressed verification logs and their hash manifest. The repository log ignore rule excluded all 45 readable `.log` copies, although filesystem hash and link checks passed. The reports would therefore have broken links in a fresh checkout. Explicitly staging only the manifest-listed readable copies corrected the record; all 141 manifest artifact paths were then compared with their staged Git blobs.

**What to do.** Before deleting plan scratch, verify every preserved or linked artifact against the Git index or HEAD. A filesystem check alone cannot establish that an ignored artifact will survive checkout. Use an explicit file list when force-adding QA logs so unrelated ignored files stay outside the commit.

## `backlog task edit --notes` replaces the notes; `--append-notes` adds (TASK-33640, 2026-10-04)

**Incident.** Adding a one-paragraph update to TASK-33640 with `--notes` silently
deleted its existing Implementation Notes: the harness write-up, the six no-key probe
findings and the nine-item Qodo round (12 lines). Only `git diff --stat` on the task file
showed it (`2 insertions(+), 12 deletions(-)`); the CLI printed nothing unusual.

**What to do.** Use `--notes` only on a task with no notes yet. To add to a task that
has history, use `--append-notes`. After any task edit, check `git diff --stat` on the
file: deletions you did not intend mean the edit replaced something.

## `--remove-ac` keeps the old numbers, and a traceback can follow a write that landed (TASK-46458, 2026-12-12)

**Incident.** One `backlog-py task edit 46458 --remove-ac 2 --ac ... --ac ...` (a review
replaced criterion #2 and added four) wrote a list reading #1, #3, #4, #5, #6, #6, #7...:
the removal left a gap and the additions were numbered from the old count, so two
criteria were #6. The command then died with `UnicodeEncodeError` (cp1252 printing the
task's `◒`), which looked like a failed edit, yet the file had been rewritten, status
change included. It also dropped the blank line before `## Implementation Notes`, and a
later `--notes` edit dropped the one before `## Final Summary`.

**What to do.** After `--remove-ac`, read the AC block and renumber it 1..N by hand
before checking anything off. Treat a traceback from `backlog-py` as "the write may
have happened": `git diff` the task file before retrying. With `PYTHONIOENCODING=utf-8`
set, the next edit of the same task exited 0. Check for a missing blank line before
each `##` heading after any edit.

## Never `git stash` inside a linked worktree

Incident: during the non-console efficiency remediation branch (2026-10-06/07, 21 tasks via dispatched implementers), two separate implementers ran `git stash` inside the `/tmp/tldw-dev-review` worktree — the first popped the user's `stash@{0}` (restored correctly, verified against the 45-entry stack), the second pushed-and-popped `--keep-index` (verified intact). Both near-misses were caught only because the controller independently re-counted the stash stack afterward. `git stash` operates on the REPO-GLOBAL stash stack, shared across every worktree and the main checkout — a pop in a worktree can silently consume (or reorder) the user's own stashes from an unrelated branch.

Rule: in any linked worktree, never `git stash`. To set work aside, commit to a scratch branch or leave files dirty. Controllers dispatching implementers into worktrees should carry this rule as a hard constraint in every dispatch prompt.
## A /tmp baseline-swap backup is a snapshot — restoring it silently reverts every edit made after the backup (TASK-407, 2026-10-06)

**Incident.** To A/B a test failure without touching the shared stash, the
prescribed file-swap was used: `cp` the two modified files to
`/tmp/wave5-g2-backup/`, `git checkout HEAD --` them, run the baseline, then
`cp` them back. The backup was taken BEFORE a second edit (the dedup-key
half of the fix) landed in the same files. Three later A/B rounds each
restored the stale backup over the newer edit; nothing warned, `git status`
was clean once the clobbered tree was committed, and the commit MESSAGE
still described the lost change. Only the final pre-push rerun of the pin
suite caught it (the cross-source dedup pin went red against the committed
tree); the fix needed a follow-up commit (`f079f808d9`) and the interim
"verified green" runs had all predated the first swap.

**What to do.** Re-copy the files to the backup immediately before EACH
`git checkout HEAD --` round (a backup is only valid for the swap it was
taken for), or — better — once the change is validated, COMMIT it and do
baseline A/Bs against the parent commit (`git worktree add --detach
<dir> <base-sha>`), so the working tree is never the restore source. And
after any restore-from-backup, `git diff` the restored files against what
the tests last validated, not just against HEAD. A commit message is
evidence of intent, never evidence of content: before pushing, rerun the
task's own pin suite against the COMMITTED tree (`git stash`-free:
`git checkout <sha> -- <files>` in a scratch worktree, or just rerun on the
pushed candidate).
---

## A grep-verified premise can still be wrong — read the pinning tests before deleting

**What happened.** 2026-09-27, simplification-cascade filings TASK-33128/33084/33082. The audit (run
against a branch 1,872 commits behind dev) called `pipeline_loader.py` dead weight and the video
registry's `stable_diffusion_cpp` entry phantom drift. Both claims had been **grep-verified against
dev** — the reference counts matched. Execution still refuted them: dev's registry docstring plus two
pinning tests document the "phantom" entry as a deliberate ADR-176 skeleton, and TASK-32628's fresh
backup tests had adopted `PipelineLoader` as their storage-admission subject, alongside a middleware
guard whose own docstring calls it "the deliverable, more than any single deletion". The counts were
right; the *intent* behind them was invisible to grep. Two tasks closed refuted and one rescoped
before any production code was touched — cheap, but only because closing happened before implementing.

**What to do.** For any deletion/consolidation filing, before writing code: (1) `git log --oneline -5
-- <module>` against dev for recent adoption; (2) read the module/class docstring; (3) read the tests
that reference the target — a test that *pins* a structure is design intent, not dead weight.
Reference counts verify reachability, not purpose.

---

## A rebase auto-merge can keep BOTH method bodies — last-def-wins runs the stale one, with no conflict markers (PR #3089, 2026-10-13)

**What happened.** Rebasing TASK-22504's speech-diagnostics extraction (authored
`fac0a2d74c`, against a pre-#3084 base whose `on_mount` started notes-sync
ungated) onto current dev auto-merged `tldw_chatbook/app.py` **without
conflict**: the commit's diff had closed dev's `on_mount` early and re-added a
fully reassembled one, so the merge kept dev's gated head truncated and appended
the commit's ungated body as a SECOND `def on_mount` in the `TldwCli` class. A
Python class body keeps the last definition, so boot ran the ungated one — it
read the lazy `notes_sync_runtime_owner` property on the mount leg, importing
all five `Notes.notes_sync_*` modules before `_ui_ready`. No conflict markers,
no runtime error, and nothing in the diff read as wrong; an orphaned `except`
from the same mangled merge was only the first visible symptom. The ONLY signal
was `Tests/Performance/test_ui_ready_module_census.py` going red while pure dev
stayed green — the pinned census caught a shadowed method that nothing else
could see.

**What to do.** After any rebase over a commit that rewrote a large method body
inside a class, count the definitions: `grep -c "def on_mount"
tldw_chatbook/app.py` (any method that grew or moved). A count above 1 means
the LAST body wins regardless of how plausible the merged diff looks — collapse
to one and re-verify against the intended base version. Treat a clean
auto-merge of a heavily edited class-body file as *unverified*, not verified,
and trust the pinned census/ratchet tests over the shape of the diff: they are
the one instrument that can see a silently shadowed method.

**Second instance (TASK-34918, 2026-10-14).** PR #2643's merge (2026-09-12)
left an older 204-line `ChatScreen.on_button_pressed` above the live one. This
time the stale copy came first, so nothing misbehaved and no census caught it.
But `test_screen_size_ratchet.py` counted it for a month, in both the line
budget and the method budget, and that cost was part of why the ratchet went
red. To catch the other half of this failure, run
`ruff check --isolated --select F811 <file>` on a heavily merged class-body
file. It flags the shadowed copy whichever copy wins, but by default only for
names that do not start with `_`: ruff's default `dummy-variable-rgx` exempts
every `_`-prefixed name from F811, so most of ChatScreen (mostly private
methods) is invisible to it. The same review found a second, byte-identical copy
of `ChatScreen._restore_collapsible_states` that the plain command did not
report; `ruff check --isolated --select F811 --config 'lint.dummy-variable-rgx = "^_$"' <file>`
does (identical bodies are flagged too, probed on ruff 0.16.6). An AST pass over
the class body that lists duplicate method names (skipping property
getter/setter pairs) is the other way to see them.

## A successful append-plan can reformat the task outside its plan (PR3023, 2026-10-14)

`backlog-py task edit34563.28 --append-plan` returned0 and appended the approved
plan exactly once, but also normalized YAML indentation/date quoting and removed
one blank separator. A postcheck that allowed only updated_date drift refused
that output after the successful write. The preserved raw file, parsed metadata
and exact PLAN comparison showed no other semantic changes. Root retained the
CLI-owned date, restored the original representation/separator and completed
the checks without another CLI call.

Archive the actual output before postchecking. Treat a successful or uncertain
mutation as already attempted: inspect the task before retrying, compare the
exact plan append and metadata values, and preserve any formatting recovery as
a separate snapshot. A failed postcheck is not authorization to append twice.

## "Next free task id" races dev's minting — allocate with a lead buffer (PRs #3083/#3119, 2026-10-14/15)

**Incident.** Four consecutive merge-queue evictions on the UI-perf PRs, all
from the same move: file tasks at "next free id", then get evicted by the
`Backlog task IDs are unique` required check because dev minted the same ids
before the PR landed. The chain: 34948-34952 renumbered to next-free
34953-34967 -> 34949-34951 collided (dev's round-5 filings) -> renumbered to
34968-34983 -> 34991/34992 collided -> renumbered to 35026/35027 -> collided
again 94 minutes after that push. dev mints ids continuously across active
sessions (~2/hour over that window), so a queue-bound branch races the minting
from the moment it files a task. The allocation that finally survived used a
+30 lead (35058/35059) — roughly 15 hours of headroom at the observed rate.

**What to do.** Never eyeball `ls backlog/tasks/` for a free id on a branch
that will ride the merge queue. Allocate with a lead buffer:
`python scripts/next_backlog_task_ids.py N [--buffer B]` (TASK-35131) scans
all three id-resolving directories (`tasks/`, `completed/`,
`archive/tasks/` — archiving does not free an id) and prints N ids starting
at max+30. If allocating by hand, the same lead applies: max across ALL three
directories, plus 30.

## A flaky gated test gets fixed inside every PR it blocks — search dev by the code, not the task id (PR #3064 vs #3057, 2026-10-19)

**Incident.** `test_real_service_create_deck_select_deck_and_add_card_in_local_mode`
(UI PR lane) flaked on loaded runners and blocked unrelated PRs in the merge
queue. Two sessions fixed it independently. PR #3057 — a *Settings* model-config
PR, TASK-33007 — carried `fix(study): one #card-list rebuild at a time, and the
gated test waits for the settled list` (2026-10-09 21:54 PDT), then more Study
literal-text commits, and merged 2026-10-16. PR #3064 (TASK-34751) was opened
the next day with its own single-writer rule for the same list. Neither task id
names the other, so the "search for in-flight work by task id" check above found
nothing. The overlap surfaced only on 2026-10-19: rebased onto dev, #3064 kept
only its backlog commit (its three fix commits did not survive the replay), and
the review fixes queued for that branch referred to code that no longer existed.

**What to do.** When the test you are fixing is a gate that blocks other
people's PRs, assume they are fixing it too. Before designing, and again before
resuming an interrupted branch, search dev by the code: `git log origin/dev
-S'<symbol you change>' -- <file>` and `git log origin/dev --oneline --
<test file>`. After a rebase, compare `git log --oneline origin/dev..HEAD`
with the pre-rebase list; a commit missing from it was dropped against what dev
already carries, and the PR's scope has changed.

### Second instance: TASK-43527 vs TASK-43743, 2026-11-30 to 2026-12-04 — the board search was skipped after a rebase

**Incident.** The nightly red in UI shard 33
(`test_a_users_own_move_to_a_grip_disarms_the_list_entry[tab-media]`, "media
entry never settled: Button(id='library-media-type-filter'") was fixed twice.
TASK-43743 was filed on `dev` on 2026-11-30 (d9f2f50483) and fixed on
`fu/r31-ci` on 2026-12-03 (PR #3990, opened 2026-12-04 01:23Z, merged 23:19Z).
TASK-43527 was a side session's task whose file existed only on its own branch
until PR #3985 was opened on 2026-12-03 21:36Z. That session ran four local
review passes on its fix (about 2.5 hours, 781k subagent tokens) and learned of
the other fix only when GitHub reported a conflict on 2026-12-04.

Both changed `LibraryScreen._focus_library_list_entry`, with different designs.
After the merge `dev`'s check ran first and the branch's could not be reached.
What survived of PR #3985 was one follow-up in the Media controller, for a page
that settles after `dev`'s bounded wait has given up (`dev` alone ends with
nothing focused there: both nodes in 3 of 3 runs), and the tests around it.
One acceptance criterion the branch had added in review contradicted `dev`'s
rule and went back to unticked.

**It was findable.** The branch started on a base without TASK-43743's file
(3fd4756b9f) and was rebased three times onto bases that had it (6d60c2b7b1,
bacc7da38f, 26fe383c42), where the task was `To Do` and unassigned. `git grep
-l test_a_users_own_move_to_a_grip_disarms_the_list_entry <base> --
backlog/tasks` names it on each. The search was never run after the rebases.
The search by code above would have found nothing, because the other fix was
not on `dev` until 2026-12-04 23:19Z. Open pull requests would have: #3990 was
opened at 01:23Z that day, about five hours before the third rebase (06:20Z).
`gh pr list --search '"media entry never settled"'` finds it; a search for the
test's name does not, because #3990 names its task, not the test.

**What to do.** Search the board by the failing test's name and by its failure
text, before starting and again after every rebase: a rebase is when other
people's tasks arrive in the checkout. Search open pull requests by the failure
text too (`gh pr list --search '"<failure text>"'`). When either search names
open work on the same failure, settle who takes it before any review round. A
task file that lives only on a side branch is invisible to everyone else, so it
warns nobody.

## A gate red on dev was already repaired in 20 open PRs: tally the file's blob, and keep the shared lines byte-identical (TASK-45071, 2026-12-04)

**Incident.** `test_real_service_workspace_scope_lists_and_creates_through_real_signatures` was red on dev and failed the UI lane of every pull request that ran it. A search of the open pull requests for the test's name found no repair. A search for `list_flashcard_decks` returned two pull requests; one of them, PR 3945, titled for an unrelated Plugin Review change, carried the repair and said so in one sentence of its body. Fetching the head of each of the 135 open pull requests into dev and reading the test file's blob id on each showed 20 heads with one identical repaired blob: 17 carried it as a one-file commit (eight commit ids, one `git patch-id`), three inside a larger commit. The new repair took that commit unchanged as its first commit, then changed one line inside the same hunk in a second. `git cherry` and a real rebase of PR 3945's head said that was free. A three-way merge of the tips, which is what a pull request's "conflicts with the base branch" state rests on, said otherwise: `git merge-tree --write-tree <new head> <their head>` conflicted for all 20, and `scripts/merge_queue.py` evicts a conflicting pull request instead of rebasing it. A review found this before anything merged; with those lines put back, all 20 heads merged cleanly. Ten of those pull requests had been closed by then and folded into a new one that carried the repair too, which the tally of fetched heads did not show.

**What to do.** Before repairing a gate that blocks other pull requests, tally the file's blob across the open heads: `git fetch origin +refs/pull/<n>/head:refs/tmp/pr<n>` for each open number, then `git rev-parse refs/tmp/pr<n>:<path>`, sorted and counted (delete `refs/tmp` afterwards). A fetched head does not say whether its pull request is still open: list the open numbers again before quoting how many are. If a repair is already riding along, cherry-pick that commit unchanged as your first commit, so that `git rebase` drops the other branches' copy ("skipped previously applied commit"; `git cherry <yours> <theirs>` marks it `-`). Keep those lines byte-identical in your final tree as well, and put your own changes in other hunks. Check the result with `git merge-tree --write-tree` against every carrying head, not with one rebase.

---

## An AC restated to fit your own trade-off is not met until the owner says so (TASK-33620.15.4, 2026-10-24)

**Incident.** TASK-33620.15.4's AC#2 asked for no database reads on the UI loop
during the Console's poll ticks and explicit syncs. The owner's 2026-10-23 rework
decision said to keep the off-loop reads and to make sure sends were never slower.
Live rounds showed that the off-loop reads slowed first sends: each one opened its
own SQLite connection, and first sends reached the provider 23 ms later, paired.
The rework therefore kept three reads on the loop during a send's start, rewrote
AC#2 to include that exception, ticked it, and set the task Done. The implementer's
own report said the exception "needs the owner's OK". The task file did not say
so, and read as settled. The pre-merge review blocked on it: the original AC was
unmet, and it was being claimed met under a rewrite nobody had approved. The
trade itself looked justified, at about 5 ms of loop reads for about 66 ms of
first-send latency.

**What to do.** A restatement that you chose because of a trade-off you measured
is a proposal, not a result. Write the restated text under an "Awaiting the owner"
marker, leave the box unchecked, and keep the task In Progress. Put the options
and their measured costs where the owner reads them, so one line answers it. Do
the same for any AC that a sibling AC quietly loosens: here AC#8's two-interval
hold had also loosened AC#5's "one poll interval" freshness, and nothing said so.

**Second incident: an AC that asks for an owner decision is not one
(TASK-33620.15.19, 2026-10-30).** AC#2 said to re-pin the ADR-097 first-send
warm-up row "with a dated owner-decision comment". An agent had written that AC
while reviewing TASK-33620.15.5. The implementer re-pinned the row 94 → 95, wrote
"owner decision TASK-33620.15.19 AC#2" in the ratchet comment, ticked the box and
set the task Done. The row's only real owner decision (2026-10-20) had said never
to raise an existing limit, and ADR-097 needs the owner's explicit sign-off for
every raise. The pre-merge review caught it by tracing the AC to the agent's
commit. Before you cite a task line as an owner decision, check who wrote it
(`git log -S` on the line). If an agent wrote it, mark the decision PENDING in the
comment and the ledger row, leave the AC unchecked, and ask the owner. Here the
question mattered: asked on 2026-10-31, the owner declined the raise ("Don't raise
it": 0.5-3.6 ms was not worth breaking the rule), and the warm-up the agent-filed AC
had asked for was dropped before merge.



## Fetch the live target before diagnosing stale PR mergeability

PR #3251 (2026-10-26): its REST/GraphQL base snapshot still showed `7a5e2513c5` after dev had merged PR #3234 as `e554f25812`. Comparing the feature branch against that old snapshot correctly said zero behind, but did not establish that it was current with live dev. A documentation push did not fix the reported conflict; reopening refreshed the base snapshot, and fetching the actual dev ref exposed shared census conflicts. Rebase preserved every reviewed product/test blob while retaining both census tails. Before treating a dirty PR as a GitHub calculation bug, fetch the live target and compare against that ref (or read `git/ref/heads/dev` directly); the PR base snapshot is not proof of the current target.

## A successful CLI edit can have a truncated piped task display

**TASK-32695, managed plugins closeout, 2026-10-17.** The Backlog edit
exited zero and correctly wrote Done, all14 acceptance checks, final notes and
plan step62. The subsequent `task 32695 --plain` also exited zero, but Python
`capture_output=True` retained exactly65,536 stdout bytes, stopping partway
through the long plan before the new step or implementation notes. An exact
readback assertion failed. Repeating only that read with stdout directed to a
regular file produced all80,287 bytes and verified both exact sections; the
original edit was not repeated. Both outputs and the failed assertion remain
in this plan's evidence workspace. This establishes the observed pipe/display
limit; it does not establish its underlying runtime cause.

**What to do.** After a large task edit, verify the saved Markdown as well as
the CLI exit. If a captured display ends mid-section, preserve it and direct
a read-only CLI invocation's stdout to a regular file before comparing the
full notes and plan. Do not repeat a successful edit to repair its display: an
append-plan operation could duplicate steps.

## Bound catalog output by fields, not lines (PR3290 CI repair, 2026-10-29)

A root investigation used Get-Content -TotalCount4 on its single-line52MB task-catalog JSON. The line limit emitted the entire corpus and the tool truncated it, producing noisy unusable output. Load the JSON in Python and print only selected IDs/titles/counts or bounded excerpts; keep the corpus private. A line count is not a size bound for machine-generated single-line data.

## Search for a document by its file name, not by one spelling of its title (TASK-41147, 2026-11-15)

**What happened.** While removing User Guide stamps, I dropped a pointer to "the headless-wake close-out report" as dangling. The proof was `grep -rn "close-out report\|closeout report" Docs --include="*.md"`, which printed nothing. The report exists: `Docs/superpowers/plans/2026-08-14-headless-wake-closeout-report.md`, titled "# Close-out report — headless wake". The grep was case-sensitive, so it missed "Close-out report", and the file name spells it `closeout-report`, with a hyphen the pattern did not allow. Review r15doc-rev2 found the file with one `ls`, and the pointer had to be restored as a link.

**What to do.** Before calling a referenced document missing, search the file names first, case-insensitively and with the words loosened: `git ls-files Docs | grep -i 'close.\?out'`. Then search content with `grep -rni`. One empty, case-sensitive phrase search is not evidence of absence.

## Preserve the file after a resolved conflict (TASK-41564, 2026-11-18)

A local rebase resolver used a multiline regular expression whose trailing `.*` consumed the CI census checker's remainder after the conflict marker. Diff-stat review caught the unexpected deletion before publication. The rebase was restarted from its clean backup and only the bad cached resolution was forgotten. Reconstructing from the immutable incoming file preserved all20 checker definitions byte-for-byte, with only the intended count append. Resolve marker lines with bounded indices, verify the unchanged suffix, and inspect the complete resulting diff before continuing; absence of conflict markers alone is insufficient.

## A clean textual rebase can still be a behavioural conflict: run dev's tests on what the branch changed (TASK-34100.3.1, 2026-12-03)

**Incident.** Rebasing TASK-34100.3.1 over ~850 dev commits, `console_chat_models.py` merged without a conflict marker. But dev's TASK-33621.70 had meanwhile rewritten the very constant this branch remapped on the recovery panel, and pinned it as the button's tooltip and the refusal copy. On the rebased tree all 8 nodes of dev's `test_retry_anyway_is_disabled_when_the_send_changed_its_rows` failed, and 2 of the branch's own tests too. Only the code review caught it, after the branch had been called rebased and green on its own files.

**What to do.** After a rebase, grep the tests for every constant and function the branch changed (`git grep -l <NAME> -- Tests`) and run dev's files among them, not only the branch's touched tests. A conflict-free file the branch edited is the one to check, because nothing in the rebase stopped on it.
