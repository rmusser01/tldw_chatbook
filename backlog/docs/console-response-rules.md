# Console response rules

Use `/omfg <what was wrong>` after a completed text answer to teach the Console a response check. For example:

```text
/omfg You claimed tests passed without saying which tests ran.
```

The Console drafts a structured rule and tests it against the recorded answer plus three synthetic controls. A successful local save activates the rule for the current Chat. The agent then attempts to repair its answer or finish missing work, retaining completed actions and the original answer.

This is an example test, not a guarantee of future model behavior. An unavailable helper, missing evidence, ambiguous applicability, malformed judge output or failed calibration is reported honestly. It does not count as passing.

## Managing rules

Open `/rules` or **Chat settings → Response rules**. Use `/rules workspace` for the Chat's named Workspace, or `/rules global` for the current local profile. The canonical **F4 Settings → Hooks → Response rules · this profile** opens the same manager.

The manager shows local pins, inherited rules and inactive drafts. Review the title, applicability, detector, correction guidance and recorded examples. Literal checks support required text, forbidden text and headings, with explicit letter-case matching. Semantic applicability and semantic checks require a judge.

Global rules can be managed from F4 before opening a Chat, or after the last Chat closes. Testing an edited rule requires an open Chat with a completed example. A change that would put a known Chat over 16 effective rules is refused before saving; disable or exclude a rule first.

**Test** creates an inactive revision. **Save** activates the exact tested definition only if its source and binding are still current. Changed criteria require testing; unchanged predicates and examples can reuse their recorded validation after explicit guidance review. If the original answer is unavailable, select a completed replacement example and Test again. Failed or cancelled testing retains the editor text and the existing pin.

**Disable here** stops a rule in the selected scope. **Exclude here** masks the logical rule, including future inherited revisions. **Delete pin** removes the local override, allowing a broader binding to apply again. **Promote** previews the exact stored revision before applying it to a Workspace or the current profile; private examples and source text stay in their original scope. Once you confirm, the manager shows **Promoting revision N to …**, its actions stay disabled and Escape keeps it open until the write finishes; it then reports whether the revision was promoted, refused or could not be saved. Ctrl+Q during the write says the change is still being saved.

Nearest scope wins: Chat, then Workspace, then current-profile global. Global rules remain local to this profile and device. Promotion is explicit.

Promoted rules retain a body-free record of their example test, so they can be disabled and enabled after the source Chat closes. Editing still requires available examples. The 8 KiB example limit applies to synthetic controls; the recorded answer uses the separate captured-context allowance.

## Checking and repair

Checks run after successful text generation and required lifecycle settlement. They use the completed answer, its original task and already available execution evidence. They do not retrieve new documents, read files or grant tool permissions.

Statuses distinguish **Checking rules**, **Passed active rules**, **Rule violation**, **Couldn't verify**, **No applicable rules** and **Correction limit reached**. Mixed results disclose unavailable checks. During an emergency stop, rules that need the judge are not run (no model call). The status reads **Couldn't verify: the emergency stop was on**, or a literal violation adds "some checks not run: the emergency stop was on". Activate a rule status to open its manager and Disable action. Current primary work and approval requests take precedence over an earlier result.

A judge call after an agent run starts only when that run has room left in its agent run budget, and no run limit (steps, model turns) has run out. At least 30 seconds of the run's time limit must be left (the judge's own limit), so the run's deadline never cuts a started judge off. A finite token limit must still hold one whole judge request: at most 73,728 tokens (64 KiB of rules and cases, the instruction, and a 4,096-token output cap). On Anthropic the judge turns thinking off wherever the model allows it, whatever the session set. A thinking budget at or above the cap makes the adapter raise max_tokens to the budget plus 1,024; and even where the session's setting would keep the cap (an adaptive effort, a small budget), thinking would share the 4,096 tokens with the verdict. The judge sends thinking disabled, or leaves it unset on the models that cannot turn it off (Fable 5, Mythos 5), which then think inside the cap. This departs from ADR-311, under which helper requests inherit the session's thinking settings, for the judge only. The Anthropic judge also sends no per-turn prompt-cache breakpoint: it is one-shot and never reads the cache back, and the run budget counts a cache write at 1.25 tokens. Its system block still carries the provider-wide cache marker, but the fixed instruction is shorter than Anthropic's minimum cacheable prefix, so nothing is cache-written: the judge's input counts one-for-one and the figure holds in budget units. Other providers keep the session's thinking settings; their adapters do not raise the cap. A provider that bills hidden reasoning outside its output cap is not covered by the figure. The stock 25,000,000-token limit leaves room; a limit of 0 means unlimited. When the run's limits leave no room, rules that need the judge are not run, and the status reads **Couldn't verify: too little agent run budget left**, or a literal violation adds "some checks not run: too little agent run budget left".

The judge's tokens are not deducted from the run budget. A single run never goes past its token limit for the judge, since the judge must fit in what is left. A repair or hook follow-up, however, runs on what was left before the judge, and its answer is judged again. Each follow-up therefore adds at most one judge request past the limit: 147,456 tokens with two native repairs, 221,184 with three follow-ups (the shared maximum), on top of the agent loop's own allowance to finish the model call that crosses the limit.

A confirmed violation can request at most two native repairs, within the shared maximum of three automatic native/hook follow-ups and 120 seconds. The remaining primary run budget can reduce these limits. Hooks keep their own authority and may veto continuation. Waiting user input takes priority; unavailable checks do not request repair.

Each helper is bounded to 30 seconds and 4,096 output tokens. The application admits at most four physical rule helpers, with at most one for a live Chat. Cancelled work retains its capacity until the actual worker finishes. Learning allows at most three candidate attempts within 120 seconds. Stop remains available after text generation while checks are running.

Helper usage appears in the existing cost totals with its own purpose and pricing. Unknown or partial usage stays explicit. These helper totals currently last for the application session.

## Local history and recovery

Private rules, fixtures, validations and assessments use local sidecar storage. They are excluded from ordinary conversation metadata, sync and export. Temporary Chats keep the same records in memory until an explicit Save adopts them atomically; failed Save retains memory state for retry. Forks do not copy Chat-local rules.

Reopening a Chat does not replay learning, checks or repairs. Imported restore data remains inactive and inert. Exact local rollback is a separate recovery operation. Removing the original answer can make an editor test require a replacement example.

Deleting a temporary example removes its private test material without preventing the remaining Chat from being saved. Independently retained rule definitions can still apply. Automatic repair feedback stays out of prompt-history recall. After reopening a repaired conversation, further checks use its recorded original task without restoring permission to run an automatic repair.

If activation succeeds but initial repair fails or is stopped, the rule remains active and the notice distinguishes that result. The original answer and completed work remain available.

Architecture: [ADR-232](../decisions/232-console-learned-response-rules.md). The [October qualification record](../../Docs/superpowers/qa/2026-10-28-console-response-rules/README.md) follows the [initial implementation review](../../Docs/superpowers/reviews/2026-10-03-console-response-rules.md).


Current Goal integration follows ADR227: the completed response is assessed using its exact admitted Goal handoff. A confirmed violation remains visible, but automatic repair is unavailable after that iteration has finished; the app does not start a second native run, reuse retired authority, or refill the Goal allowance.
