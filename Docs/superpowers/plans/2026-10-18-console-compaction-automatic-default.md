# Console compaction automatic default — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Flip Console compaction to automatic-by-default (amending ADR-052 via ADR-237) with a one-time config migration, and add per-model trigger/target thresholds.

**Architecture:** Pure policy-layer change — the compaction service, admission fence, and failure copy are untouched (they already behave correctly under AUTOMATIC). Migration rides TASK-26040's `config_schema_version` machinery. Thresholds add one precedence layer (conversation > global > per-model > app) via a dedicated reader, never a per-conversation override field.

**Tech Stack:** Python ≥3.12, pytest; no new dependencies.

**Spec:** `Docs/superpowers/specs/2026-10-18-console-compaction-automatic-default-design.md` (read it first; this plan argues from it)

## Global Constraints

- **Anchors are approximate — locate by symbol.** `config.py` and other files are under concurrent edits by sibling sessions; every line number below was accurate at planning time only. Find each edit site by the named symbol (`CONFIG_TOML_CONTENT`, `_CURRENT_CONFIG_SCHEMA_VERSION`, `_CONFIG_MIGRATIONS`, `ConsoleContextPolicyDefaults`), never by line number.
- **Re-verify `_CURRENT_CONFIG_SCHEMA_VERSION` against the branch base before bumping** (`git show <base>:tldw_chatbook/config.py | grep -n "_CURRENT_CONFIG_SCHEMA_VERSION"`). If another session already landed a v2 migration, take the next free number and use it consistently everywhere (migration key, template value, tests). Same check for the schema-8 constant in the companion plan.
- **ADR-237 numbers are provisional until merge** — if `backlog/decisions/237-*` or `238-*` is claimed on dev at merge time, renumber per `backlog/docs/lessons-backlog-hygiene.md` (grep both `ADR-237` and `ADR 237` forms).
- No new dependencies; no Settings UI beyond the one honesty note; no new per-conversation persistence (the sparse-override contract stands).
- Targeted test runs only — never a full sweep without the owner's opt-in (AGENTS.md).
- Never `git stash` (repo-global stack, shared with sibling sessions). Use a worktree; commit early.
- Conventional commit messages; each task ends with its task file's status/plan updated and committed with the change.

## Task 0: Worktree + governing docs carry-over (both tasks)

**Files:**
- Create branch `feat/38574-compaction-automatic-default` in a fresh worktree (per `using-git-worktrees`), based on current `origin/dev`.
- Copy from the main checkout into the worktree (they are untracked there): `Docs/superpowers/specs/2026-10-18-console-compaction-automatic-default-design.md`, this plan, `backlog/decisions/237-console-compaction-automatic-default.md`, `backlog/tasks/task-38574 - Console-compaction-automatic-default.md`, `backlog/tasks/task-38575 - Per-model-compaction-thresholds.md`.

- [ ] **Step 1:** Create the worktree and branch from `origin/dev`; copy the five files above into it.
- [ ] **Step 2:** Commit: `git add <the five paths> && git commit -m "docs(console): ADR-237 + spec + plan for compaction automatic default (TASK-38574/38575)"`.
- [ ] **Step 3:** Verify `git log --oneline -1` says what you meant (lessons: a successful commit is not a commit that says what you meant).

## Task 1: Default flip + config schema v2 migration (TASK-38574)

**Files:**
- Modify: `tldw_chatbook/Chat/console_context_policy.py` (the `ConsoleContextPolicyDefaults.compaction_mode` field default)
- Modify: `tldw_chatbook/config.py` (three sites: the `CONFIG_TOML_CONTENT` `compaction_mode` line; the template's `config_schema_version` line; the migration registry region — `_CURRENT_CONFIG_SCHEMA_VERSION`, `_CONFIG_MIGRATIONS`, and a new migration function near them)
- Modify: `Tests/test_config_console_defaults.py` (two stale `"ask"` default assertions)
- Create: `Tests/test_config_migration_compaction_default.py`
- Modify: `backlog/decisions/052-console-conversation-memory-and-compaction-policy.md` (amended-by pointer)

**Interfaces:**
- Produces: `_migrate_config_v1_to_v2(config_dict: dict) -> None` registered as `_CONFIG_MIGRATIONS[2]` (name the version key you actually bumped); `ConsoleContextPolicyDefaults().compaction_mode is ContextCompactionMode.AUTOMATIC`.

- [ ] **Step 1: Orient on the migration machinery.** Read `config.py` around `_CURRENT_CONFIG_SCHEMA_VERSION`, `_CONFIG_MIGRATIONS`, `migrate_config_forward`, `migrate_config_file_if_needed` (search the symbols). Confirm current version is 1 and the migrations dict is empty; per Global Constraints, adjust the target number if not. Note the exact registration idiom (function-registered vs inline-lambda) and mirror it.
- [ ] **Step 2: Write the failing tests.**

```python
# Tests/test_config_migration_compaction_default.py
"""TASK-38574: config schema v2 migrates untouched ask → automatic, once."""
from tldw_chatbook import config
from tldw_chatbook.Chat.console_context_policy import (
    ConsoleContextPolicyDefaults,
    ContextCompactionMode,
)


def _cfg(mode: str, version: int) -> dict:
    return {
        "config_schema_version": version,
        "console": {"compaction_mode": mode},
    }


def test_policy_default_is_automatic():
    assert (
        ConsoleContextPolicyDefaults().compaction_mode
        is ContextCompactionMode.AUTOMATIC
    )


def test_template_defaults_to_automatic():
    assert config.DEFAULT_CONFIG_FROM_TOML["console"]["compaction_mode"] == "automatic"


def test_template_carries_current_schema_version():
    assert (
        config.DEFAULT_CONFIG_FROM_TOML["config_schema_version"]
        == config._CURRENT_CONFIG_SCHEMA_VERSION
    )


def test_migration_flips_untouched_ask():
    cfg = _cfg("ask", version=config._CURRENT_CONFIG_SCHEMA_VERSION - 1)
    config.migrate_config_forward(cfg)
    assert cfg["console"]["compaction_mode"] == "automatic"


def test_migration_leaves_off_and_existing_automatic():
    for mode in ("off", "automatic"):
        cfg = _cfg(mode, version=config._CURRENT_CONFIG_SCHEMA_VERSION - 1)
        config.migrate_config_forward(cfg)
        assert cfg["console"]["compaction_mode"] == mode


def test_migration_never_reflips_deliberate_ask():
    cfg = _cfg("ask", version=config._CURRENT_CONFIG_SCHEMA_VERSION)
    config.migrate_config_forward(cfg)
    assert cfg["console"]["compaction_mode"] == "ask"


def test_migration_idempotent():
    cfg = _cfg("ask", version=config._CURRENT_CONFIG_SCHEMA_VERSION - 1)
    config.migrate_config_forward(cfg)
    first = cfg["console"]["compaction_mode"]
    config.migrate_config_forward(cfg)
    assert cfg["console"]["compaction_mode"] == first == "automatic"
```

(If `migrate_config_forward`'s real signature differs from dict-in-place — some implementations take/return the parsed config — adapt the call sites of these tests, not their assertions.)

- [ ] **Step 3: Run to verify failure.** `python -m pytest Tests/test_config_migration_compaction_default.py -v` → expect failures: template still says `"ask"`, defaults still ASK, migration no-ops.
- [ ] **Step 4: Implement.**
  - `console_context_policy.py`: `compaction_mode: ContextCompactionMode = ContextCompactionMode.AUTOMATIC` (the dataclass field default).
  - `config.py` template (`CONFIG_TOML_CONTENT`): `compaction_mode = "automatic"             # ask, automatic, off` and bump the template's `config_schema_version` to the target value.
  - `config.py` migration region:

```python
def _migrate_config_v1_to_v2(config_data: dict) -> None:
    """Schema v1 → v2 (ADR-237): untouched ask → automatic, only-if-equals.

    A deliberate post-migration "ask" never re-flips: this entry runs only for
    files whose recorded schema version is below 2.
    """
    console = config_data.get("console")
    if isinstance(console, dict) and console.get("compaction_mode") == "ask":
        console["compaction_mode"] = "automatic"
```

  Register it in the migrations registry at the key you bumped to (e.g. `_CONFIG_MIGRATIONS[2] = _migrate_config_v1_to_v2`), matching the registry's existing idiom exactly.

- [ ] **Step 5: Run to verify pass.** `python -m pytest Tests/test_config_migration_compaction_default.py -v` → PASS.
- [ ] **Step 6: Update stale default assertions.** In `Tests/test_config_console_defaults.py`, the two assertions that a missing config file / the template expose `compaction_mode == "ask"` flip to `"automatic"`. Then sweep for stragglers: `grep -rn "compaction_mode" Tests/ | grep -i '"ask"'` — for every behavioral ASK test found (e.g. `test_console_compaction_ask_hold.py`, `test_console_context_compaction.py`, `test_console_context_budget_routes.py`), pin ASK explicitly via overrides/parameters rather than relying on the old default; do not delete the tests.
- [ ] **Step 7: ADR-052 pointer.** Under ADR-052's `Status:` line add: `Amended by: [ADR-237](237-console-compaction-automatic-default.md) — compaction default → automatic; per-model threshold layer (2026-10-18). The other defaults ruled here are unchanged.`
- [ ] **Step 8: Targeted regression run.** `python -m pytest Tests/test_config_console_defaults.py Tests/Chat/test_console_context_compaction.py Tests/Chat/test_console_compaction_ask_hold.py Tests/Chat/test_console_context_budget_routes.py Tests/UI/test_settings_context_memory_controls.py -x -q`. Fix any test that silently depended on default-ASK by pinning, not by deleting.
- [ ] **Step 9: Update TASK-38574** — set `status: In Progress` (Step 1 of execution), and at completion tick ACs, add Implementation Notes (approach, files, the comment-strip cost acknowledgment), `status: Done`.
- [ ] **Step 10: Commit.** `git add tldw_chatbook/Chat/console_context_policy.py tldw_chatbook/config.py Tests/test_config_migration_compaction_default.py Tests/test_config_console_defaults.py backlog/decisions/052-console-conversation-memory-and-compaction-policy.md "backlog/tasks/task-38574 - Console-compaction-automatic-default.md" && git commit -m "feat(console): compaction defaults to automatic + config schema v2 migration (TASK-38574, ADR-237)"`. Read back `git log --oneline -1`.

## Task 2: Per-model compaction thresholds (TASK-38575)

**Files:**
- Modify: `tldw_chatbook/Chat/console_context_policy.py` (parser + resolution layer)
- Modify: `tldw_chatbook/config.py` (template key near `compaction_mode`; `_FREEFORM_CONFIG_PREFIXES` registration)
- Modify: `tldw_chatbook/Chat/console_context_compaction.py` (the two send-path `resolve_context_policy` call sites — locate by `resolve_context_policy(`; both hold a `resolution` object with `.model` and `.provider`)
- Modify: `tldw_chatbook/UI/Screens/settings_context_memory.py`, `tldw_chatbook/Widgets/Console/console_context_controls.py` (honesty note)
- Create: `Tests/Chat/test_console_context_policy_model_thresholds.py`

**Interfaces:**
- Consumes: `ConsoleContextPolicyOverrides`, `_validate_ratio`, `_validate_hysteresis`, `merge_context_policy`, `resolve_context_policy` (all in `console_context_policy.py`).
- Produces (Task 3 of the companion plan and the UI note consume nothing from here; this task is leaf):
  - `ModelCompactionThreshold` dataclass (`trigger_ratio: float`, `target_ratio: float`)
  - `parse_compaction_model_thresholds(raw: Mapping[str, object] | None) -> dict[str, ModelCompactionThreshold]`
  - `resolve_context_policy(..., model_keys: Sequence[str] | None = None, model_thresholds: Mapping[str, ModelCompactionThreshold] | None = None)`
  - `merge_context_policy(..., model_ratio_layer: ModelCompactionThreshold | None = None)`

- [ ] **Step 1: Write the failing tests.**

```python
# Tests/Chat/test_console_context_policy_model_thresholds.py
"""TASK-38575: per-model threshold layer — isolation, ordering, key forms."""
import pytest

from tldw_chatbook.Chat.console_context_policy import (
    ConsoleContextCapacity,
    ConsoleContextPolicyOverrides,
    ModelCompactionThreshold,
    parse_compaction_model_thresholds,
    resolve_context_policy,
)


def _capacity() -> ConsoleContextCapacity:
    return ConsoleContextCapacity(model_context_window_tokens=100_000)


def test_parse_isolated_per_entry():
    parsed = parse_compaction_model_thresholds(
        {"gpt-5.2": {"trigger_ratio": 0.9, "target_ratio": 0.6},
         "bad-model": {"trigger_ratio": 0.3, "target_ratio": 0.5}}  # violates gap
    )
    assert set(parsed) == {"gpt-5.2"}


def test_parse_key_normalization():
    parsed = parse_compaction_model_thresholds(
        {"  GPT-5.2 ": {"trigger_ratio": 0.9, "target_ratio": 0.6}}
    )
    assert "gpt-5.2" in parsed


def test_layer_order_model_beats_app_loses_to_global_and_conversation():
    thresholds = {"gpt-5.2": ModelCompactionThreshold(0.9, 0.6)}
    base = resolve_context_policy(
        capacity=_capacity(),
        model_keys=("gpt-5.2",),
        model_thresholds=thresholds,
    )
    assert base.policy.trigger_ratio == 0.9
    with_global = resolve_context_policy(
        capacity=_capacity(),
        global_overrides=ConsoleContextPolicyOverrides(trigger_ratio=0.7, target_ratio=0.4),
        model_keys=("gpt-5.2",),
        model_thresholds=thresholds,
    )
    assert with_global.policy.trigger_ratio == 0.7
    with_conv = resolve_context_policy(
        capacity=_capacity(),
        conversation_overrides=ConsoleContextPolicyOverrides(trigger_ratio=0.85, target_ratio=0.5),
        model_keys=("gpt-5.2",),
        model_thresholds=thresholds,
    )
    assert with_conv.policy.trigger_ratio == 0.85


def test_provider_slash_model_key_form_matches():
    thresholds = {"openai/gpt-5.2": ModelCompactionThreshold(0.92, 0.65)}
    resolved = resolve_context_policy(
        capacity=_capacity(),
        model_keys=("gpt-5.2", "openai/gpt-5.2"),
        model_thresholds=thresholds,
    )
    assert resolved.policy.trigger_ratio == 0.92


def test_no_model_keys_skips_layer():
    resolved = resolve_context_policy(capacity=_capacity())
    assert resolved.policy.trigger_ratio == 0.80  # app default
```

- [ ] **Step 2: Run to verify failure.** `python -m pytest Tests/Chat/test_console_context_policy_model_thresholds.py -v` → import error (`ModelCompactionThreshold` missing).
- [ ] **Step 3: Implement in `console_context_policy.py`.**

```python
from collections.abc import Sequence  # extend the existing imports
from loguru import logger


@dataclass(frozen=True)
class ModelCompactionThreshold:
    """Per-model trigger/target override (ADR-237; global-scope only)."""

    trigger_ratio: float
    target_ratio: float


def parse_compaction_model_thresholds(
    raw: Mapping[str, object] | None,
) -> dict[str, ModelCompactionThreshold]:
    """Parse ``[console] compaction_model_thresholds`` with per-entry isolation.

    An invalid entry is dropped with a warning; it must never raise through the
    shared policy parse (whose failure fallback drops ALL global overrides).
    """
    if not isinstance(raw, Mapping):
        return {}
    parsed: dict[str, ModelCompactionThreshold] = {}
    for raw_key, raw_value in raw.items():
        key = str(raw_key).strip().casefold()
        entry = raw_value if isinstance(raw_value, Mapping) else {}
        try:
            trigger = _optional_float(entry, "trigger_ratio")
            target = _optional_float(entry, "target_ratio")
            if trigger is None or target is None:
                raise ContextPolicyError(
                    "entry requires numeric trigger_ratio and target_ratio"
                )
            _validate_ratio("trigger_ratio", trigger)
            _validate_ratio("target_ratio", target)
            _validate_hysteresis(trigger, target)
        except ContextPolicyError as exc:
            logger.warning(
                "Dropping invalid compaction_model_thresholds entry {}: {}",
                raw_key,
                exc,
            )
            continue
        parsed[key] = ModelCompactionThreshold(
            trigger_ratio=trigger, target_ratio=target
        )
    return parsed
```

  Extend `merge_context_policy` with `model_ratio_layer: ModelCompactionThreshold | None = None`; inside its `selected()` helper, after conversation and global, before base, apply the layer for the two ratio fields only:

```python
        if model_ratio_layer is not None and name in ("trigger_ratio", "target_ratio"):
            return getattr(model_ratio_layer, name)
```

  (placed after the conversation/global lookups return None, before `getattr(base, name)`; the surrounding code validates the merged result as before — a cross-layer hysteresis violation surfaces as a validation error handled by existing call-site fallback.)

  Extend `resolve_context_policy` with `model_keys` / `model_thresholds` params; resolve the layer first-match over the given keys and pass it to `merge_context_policy`:

```python
    model_ratio_layer = None
    if model_keys and model_thresholds:
        for key in model_keys:
            entry = model_thresholds.get(str(key).strip().casefold())
            if entry is not None:
                model_ratio_layer = entry
                break
```

- [ ] **Step 4: Run to verify pass.** `python -m pytest Tests/Chat/test_console_context_policy_model_thresholds.py -v` → PASS.
- [ ] **Step 5: Config registration.** In `config.py`: add the template key directly after the `compaction_mode` line — `compaction_model_thresholds = {}       # e.g. { "gpt-5.2" = { trigger_ratio = 0.90, target_ratio = 0.60 } }` (TOML form: use inline-table syntax valid in the template; if the template's style guide avoids inline tables, ship the key commented with the example). Register under `_FREEFORM_CONFIG_PREFIXES` mirroring the existing `reasoning_history_overrides` entry's exact form.
- [ ] **Step 6: Wire the send path.** In `console_context_compaction.py`, at BOTH `resolve_context_policy(` call sites (each has a `resolution` in scope): build the layer inputs from the same console-config source the surrounding code already uses for global overrides, and pass them:

```python
        model_thresholds = parse_compaction_model_thresholds(
            console_config.get("compaction_model_thresholds") if isinstance(console_config, Mapping) else None
        )
        # ... into the existing call:
        resolve_context_policy(
            capacity=...,
            global_overrides=...,
            conversation_overrides=...,
            model_keys=(
                resolution.model,
                f"{resolution.provider}/{resolution.model}",
            ),
            model_thresholds=model_thresholds or None,
        )
```

  (Orientation: find the variable holding the `[console]` mapping at each site — it is the argument to `context_policy_overrides_from_console_config` nearby. If a site has no such mapping in scope, thread it from its caller; do not invent a second config read path.)
- [ ] **Step 7: Honesty note on preview surfaces.** In `settings_context_memory.py` and `console_context_controls.py`, where the trigger/target values are rendered, add one line shown only when the map is non-empty: `Per-model thresholds may apply on send.` — condition: `bool(parse_compaction_model_thresholds(<the console mapping>.get("compaction_model_thresholds")))`. Match each surface's existing static-label idiom (no new CSS classes, no token changes — plain `Static`/label text like neighboring copy).
- [ ] **Step 8: Targeted run.** `python -m pytest Tests/Chat/test_console_context_policy_model_thresholds.py Tests/Chat/test_console_context_compaction.py Tests/UI/test_settings_context_memory_controls.py Tests/UI/test_console_shared_context_policy.py Tests/Backup_Recovery/test_context_policy_config_lifetime.py -x -q`. Add one UI test asserting the note renders when the map is non-empty and not when empty (in the existing test module for each surface).
- [ ] **Step 9: Update TASK-38575** (In Progress at start; ACs ticked + Implementation Notes at end).
- [ ] **Step 10: Commit.** `git add tldw_chatbook/Chat/console_context_policy.py tldw_chatbook/config.py tldw_chatbook/Chat/console_context_compaction.py tldw_chatbook/UI/Screens/settings_context_memory.py tldw_chatbook/Widgets/Console/console_context_controls.py Tests/Chat/test_console_context_policy_model_thresholds.py "backlog/tasks/task-38575 - Per-model-compaction-thresholds.md" && git commit -m "feat(console): per-model compaction thresholds layer (TASK-38575, ADR-237)"`. Read back `git log --oneline -1`.

## Verification (plan-level)

- [ ] Live verification per `backlog/docs/lessons-live-verification.md`: one long default-config conversation compacts without prompting; a per-model threshold entry shifts the trigger on send while the Settings preview shows the note; an upgrading config with untouched `ask` migrates once and keeps hand-edited values otherwise.
