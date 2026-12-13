# ADR-104: Use token-budgeted replaceable tool working sets

Status: Accepted
Date: 2026-08-30
Related Task: [TASK-15261](../tasks/task-15261%20-%20Replace-the-fixed-active-tool-cap-with-token-budgeted-discovery.md)
Supersedes: The fixed-count active-set clause in the progressive-tool-disclosure section of the [agent runtime vertical-slice design](../../Docs/superpowers/specs/2026-07-12-agent-runtime-vertical-slice-design.md)

## Decision

Agent catalog disclosure is governed by estimated model-visible schema tokens,
not tool counts.

The runtime uses 10% of the selected model's context window as the schema-share
threshold for automatically disclosing the complete allowed catalog. Direct
disclosure additionally requires the projected complete first request to fit
after the response reserve. Core runtime tools such as `find_tools`,
`load_tools`, and `spawn_subagent` retain their existing independent gates and
sit outside the schema-share threshold, but they are included in whole-request
fit checks.

At run start, the registry probes allowed catalog schemas in stable order. If
the complete allowed catalog fits the 10% threshold and its projected first
request fits, every schema is disclosed directly and discovery tools are
omitted. The schema-share probe may stop as soon as the threshold is exceeded.
An invalid model limit, failed schema load, failed token estimate, or
over-budget first request selects deferred discovery rather than guessing that
the catalog fits. Costing measures the complete provider-visible schema set
rather than summing individually measured schemas, so protocol wrappers, list
delimiters, and tokenizer boundaries are included.

For deferred catalogs, `find_tools` searches every allowed catalog entry. It
ranks exact-name, name-prefix, name-substring, and description matches in that
order, with deterministic name/id tie-breaking, and returns at most eight
entries. `load_tools` resolves ids and bare names, deduplicates by model-facing
name, and admits every requested schema whose projected next provider request
fits the model context after the configured response reserve. The projection
uses the live request builder and includes messages, system content, runtime
schemas, the candidate catalog set, and the deterministic load result. One
oversized schema cannot prevent a later smaller requested schema from being
considered.

The 10% value is not a hard ceiling on deferred tools. A schema larger than 10%
can be loaded when its complete next request fits; a long conversation may have
less than 10% available. This keeps every provider-valid schema eligible for
loading while rejecting a candidate whenever the existing estimator cannot
prove its next request fits.

Selection returns a structured, side-effect-free result distinguishing
accepted schemas, budget omissions, and invalid inputs. Each successful
`load_tools` call then replaces the catalog working set and the permission
gate's disclosed-name set as one runtime commit, atomic with respect to later
model turns and tool dispatch. It does not append to a lifetime set. A later
load can always replace earlier tools; the runtime has no permanent `no room`
state. Previously replaced tools can be found and loaded again when needed.

`load_tools` must be the only call in its model-produced batch. A mixed or
repeated load batch refuses the load and preserves the old set, while ordinary
calls continue against the pre-batch set. This makes authorization independent
of provider call ordering.

## Context

The original vertical slice used a small-catalog shortcut of eight tools and a
run budget of eight active tools. Those values were raised to 16 and 24 without
a provider limit or benchmark establishing either number. Because loaded tools
were never removed, the active-tool budget was a one-way ratchet. Once full, a
valid later tool could be registered, permitted, and discoverable but still
unusable.

The shipped catalog is already larger than the direct-disclosure count. MCP
providers register after built-in, local, and Library providers, so fixed
prefix/count behavior creates an avoidable risk that registration order affects
reachability. Current Codex and Claude Code designs instead defer large catalogs
and expose bounded relevant subsets; Claude Code's automatic policy uses tool
schema cost relative to the model context rather than an arbitrary catalog
count.

This is a runtime and provider-boundary contract: it changes which schemas enter
model context, which names the permission gate may execute, and how future tool
providers scale. An ADR is therefore required.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Keep 24 and raise it again | Moves the failure point without removing registration-order sensitivity or permanent exhaustion. |
| Make the count configurable | Exposes an implementation accident to users and still ignores schema size and model context. |
| Keep a sticky token-bounded set with LRU eviction | Requires usage timestamps, eviction ordering, and compaction semantics the runtime does not otherwise have. Atomic replacement provides deterministic bounded context with less state. |
| Load every catalog schema before deciding | Defeats cheap catalog listing for large or remote providers. The start probe stops once the 10% threshold is exceeded. |
| Remove all bounds | Large schema payloads consume context, increase latency/cost, and reduce tool-selection accuracy. |

## Consequences

Catalogs with many compact schemas may disclose more than 24 tools directly;
catalogs with a few very large schemas may use discovery. Tool reachability no
longer depends on having unused lifetime slots, and a schema larger than the
automatic-disclosure threshold is not permanently excluded.

A model that replaces its working set must reload an earlier tool before using
it again. Search and load therefore remain model-visible operations, but only
for catalogs whose actual schema cost warrants them.

`RunBudget.max_active_tools` and `DIRECT_DISCLOSE_THRESHOLD` are removed.
Historical plans and reviews keep their original values as provenance;
normative runtime, task, user, and architecture documentation describe the new
contract.

The 10% automatic-disclosure threshold and eight-result search default are
code-owned policy constants. They are not new Settings controls in this task.
Any later user or administrator configurability requires evidence, bounds, and
a separate task.

## Verification

- Unit tests prove count-independent direct/deferred disclosure using injected
  schema token costs and a history-heavy first-request case.
- Runtime tests prove a second load replaces the first working set, mixed
  batches do not mutate it, and no path returns `no room`.
- Service tests prove native and fence schema estimates use the complete
  provider-visible set representation, large singleton schemas remain
  reachable when the next request fits, and permission names stay in lockstep
  with replacement.
- A production-shaped integration test registers MCP last and proves
  find → load → ask/approve → execute.
- Existing agent-runtime, Console bridge, MCP permission, and tool-catalog
  shards remain green.

## Links

- [Design specification](../../Docs/superpowers/specs/2026-08-30-token-budgeted-tool-discovery-design.md)

## 2026-10-31 amendment: Console light surface and preview accounting

TASK-34100.5.3 narrows ordinary Console sends to the named light set (date/time,
calculator and gated ask-user), plus explicitly enabled built-ins and admitted
user sources. `tools.full_agent_tools_enabled` defaults off when absent, including
upgraded profiles. Explicitly admitted skill turns, narrow Goal launches, and
existing live agent work retain their established full-surface exceptions. These
exceptions do not create permission or folder authority; code-review providers,
plugin ceilings, continuation custody and every existing gate still apply.

Preflight reuses the selected first-request plan and request composers: native
schemas remain provider tool rows; fenced schemas and light/runtime guidance are
counted in their actual system-prompt representation. Mutable session prompts and
admitted skill bindings are current-turn inputs, separate from remembered catalog
and runtime capability snapshots. Text that merely mentions a skill grants nothing.
ADR-253's compact/plain plans remain frozen: previews must not append progress
schemas or guidance that dispatch would omit.

Remembered source composition is a qualified estimate until dispatch composes the
current sources. Previewing must not open providers, read secrets or perform network
I/O. Dispatch remains the authoritative selected tool count and budget check. This
trades exact early source freshness for a cheap, non-owning preview.

Full mode's fallback order is set by the 2026-12-11 amendment below ("the light set
is full mode's last rung"), which replaces the deferral recorded here. Historical
no-tools/inbox-only traces predate compact discovery and are not current guarantees.
No new runtime authority or capacity limit is introduced by these repairs.

The live Next request estimate retains current draft, history and session-prompt
changes. It adds the last prepared native tool share and signed system-prompt delta
(rendered prompt minus original prompt), explicitly as remembered overhead. The
delta is measured once at preflight using the existing pure prompt-only preparation
seam; the empty user row is counting input, never dispatched. No history reprocessing,
source discovery, provider transport, reservation or ledger write is introduced.
This ephemeral display metadata neither changes prepared totals nor persists a new
format. Unknown current estimates remain unknown; the last-request breakdown remains
historical. Changed sources or tool selection may make remembered overhead stale
until another preflight, so dispatch accounting remains authoritative.

## 2026-12-11 amendment: the light set is full mode's last rung (TASK-34100.5.3.1)

Owner ruling, 2026-11-28 (recorded in TASK-34100.5.3.1's notes). With Full agent
tools on, an ordinary Console send plans its first request in this order:

1. ordinary direct disclosure, or deferred discovery (`find_tools`/`load_tools`)
   when the direct set does not fit;
2. ADR-253's compact discovery;
3. **the light set**: plain chat's safe set (`LIGHT_SURFACE_TOOL_NAMES`: date and
   time, calculator, ask-user) intersected, in order, with the send's allowed tools;
4. plain chat, with no tools.

ADR-253's ordering above the rung is unchanged. The rung is admitted all or nothing
by the test light mode's direct set already uses: its schemas within 10% of the
planning window, and the whole request within the window less the reply reserve.
It never carries a subset.

**Runtime-free.** The rung is planned and sent with the light direct prompt (the
session prompt, or the neutral one-liner, plus the "answer directly" line), never
the agent operating prompt or the run-log section. It carries no runtime schemas:
no `spawn_subagent`, fleet tools, skill tools, chat fork or new chat, run-log tools,
`find_tools`/`load_tools` or progress reader. It carries no agent definitions and a
fleet size of one, and its workspace note is built for its own tools. Dispatch
matches the disclosure: the run gets `max_subagents` 0; no fork/new-chat,
skill-install, skill-script, managed-promotion or worktree closure; and no new fleet
coordinator or progress inbox. Children an existing fleet already has keep running.

**Frozen like a compact plan.** The rung keeps its input-token ceiling (the planning
window less the reply reserve) for the whole run, so no late progress schema or
instruction is added after planning (ADR-253).

**Overrides and scope.** The rung is drawn from the send's allowed tools after
ADR-375 session overrides and goal scope have narrowed them. A light tool disabled
for the session, or whose own gate is off (`ask_user`), is not carried.

**Which sends.** Ordinary full-surface sends only. A `$skill` turn, a goal iteration,
a review-bound run and a workflow child keep ADR-253's fallback to plain chat. Light
mode keeps its own ladder (the 2026-10-31 amendment and its safe-set rule). The
request preview, and the context meter after a full send (from that send's
remembered inputs), re-plan with the same inputs, so they count the rung's tools and
never add the progress reader to it. Before the app's first full send the meter's
shared-registry estimate sizes the rung as a send in the default workspace does,
with the MCP hub's kill switch off. With the kill switch on it still sizes the rung
with the config's ask_user, which that send does not compose, and in another
workspace the rung's note differs. Its other shapes, and the pre-send Request
estimate, stay a qualified estimate (TASK-34100.5.3.1.1).

**When it fires.** Measured on 2026-12-11 on dev 647f3e6484 with
`catalog_schema_tokens`, the planner's own measure (fenced: the Qwen2.5-0.5B GGUF id
on llama.cpp; native: gpt-4 on OpenAI). `find_tools` lists the deferred catalog in
its description, capped at 700 characters, so compact discovery has a range. The cap
bounds characters, not tokens: the capped figures below are the production catalog's
listing, and a listing of many short, distinct-prefix names packs more tokens into the
same 700 characters.

| Request part | Fenced | Native |
|---|---|---|
| Light set with ask_user | 780 | 483 |
| Light set without ask_user | 271 | 131 |
| Compact: find_tools (empty to the production catalog's capped listing) + load_tools + read_agent_messages | 338 to 617 | 181 to 460 |
| Compact without the progress reader, empty listing | 264 | 119 |
| Light "answer directly" line | 14 | 14 |
| Compact discovery line, plus the progress instructions | 26, plus 51 | 26, plus 51 |

- With ask_user off (`[tools] ask_user_enabled = false`, the local-tools master
  switch off, or ask_user disabled for the session), the light set and its line
  (285 fenced, 145 native) are no larger than the smallest compact request and
  smaller than any compact request that carries the progress reader. This is the
  band the rung exists for: there, turning Full agent tools on used to leave fewer
  tools than light mode.
- With ask_user on and fenced tools, for the catalogs measured, the light set (794
  with its line) is larger than compact discovery at any of their listings (at most
  694): wherever compact fails, the rung fails too, and the send stays tool-less, as
  light mode would send it.
- With ask_user on and native tools, for the catalogs measured, a listing near the
  700-character cap makes compact (up to 537 with its lines) larger than the light
  set (497), so the rung can fire in that band of about 40 tokens.
- Neither bound is universal, because the cap bounds characters. In a code-review
  probe (2026-12-12), 60 short tools with distinct prefixes filled the listing with
  enough tokens that the rung, ask_user included, fired at 2,694-2,706 words fenced
  and 2,848-3,000 native.

These are measurements of today's schemas; re-measure after a schema change
(lessons-live-verification.md, "Re-run size-sensitive live checks after a rebase").

**Rejected alternatives.** Offering the light set before compact discovery would
trade catalog reachability for three tools, against ADR-253. Building the rung with
the full-mode runtime flags would disclose sub-agents, skills, chat forks and
run-log tools that the rung's budget never counted.
