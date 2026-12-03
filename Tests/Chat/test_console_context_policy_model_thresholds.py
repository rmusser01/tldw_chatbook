# Tests/Chat/test_console_context_policy_model_thresholds.py
"""TASK-38575: per-model threshold layer — isolation, ordering, key forms."""

from tldw_chatbook.Chat.console_context_policy import (
    ConsoleContextCapacity,
    ConsoleContextPolicyOverrides,
    ModelCompactionThreshold,
    compaction_model_keys,
    context_policy_overrides_from_console_config,
    parse_compaction_model_thresholds,
    resolve_context_policy,
)
from tldw_chatbook.config import DEFAULT_CONFIG_FROM_TOML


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


def test_parse_rejects_blank_or_non_string_keys():
    parsed = parse_compaction_model_thresholds(
        {
            "": {"trigger_ratio": 0.9, "target_ratio": 0.6},
            "   ": {"trigger_ratio": 0.9, "target_ratio": 0.6},
            "gpt-5.2": {"trigger_ratio": 0.9, "target_ratio": 0.6},
        }
    )
    assert set(parsed) == {"gpt-5.2"}


def test_layer_order_conversation_beats_model_beats_global_and_app():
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
    assert with_global.policy.trigger_ratio == 0.9
    assert with_global.policy.target_ratio == 0.6
    # Non-ratio global overrides remain intact while per-model adjusts ratios.
    default_console = DEFAULT_CONFIG_FROM_TOML["console"]
    from_defaults = resolve_context_policy(
        capacity=_capacity(),
        global_overrides=context_policy_overrides_from_console_config(default_console),
        model_keys=compaction_model_keys("openai", "gpt-5.2"),
        model_thresholds=thresholds,
    )
    assert from_defaults.policy.trigger_ratio == 0.9
    assert from_defaults.policy.target_ratio == 0.6
    with_conv = resolve_context_policy(
        capacity=_capacity(),
        global_overrides=ConsoleContextPolicyOverrides(trigger_ratio=0.7, target_ratio=0.4),
        conversation_overrides=ConsoleContextPolicyOverrides(trigger_ratio=0.85, target_ratio=0.5),
        model_keys=("gpt-5.2",),
        model_thresholds=thresholds,
    )
    assert with_conv.policy.trigger_ratio == 0.85
    assert with_conv.policy.target_ratio == 0.5


def test_provider_slash_model_key_form_beats_bare_model():
    thresholds = {
        "gpt-5.2": ModelCompactionThreshold(0.85, 0.55),
        "openai/gpt-5.2": ModelCompactionThreshold(0.92, 0.65),
    }
    resolved = resolve_context_policy(
        capacity=_capacity(),
        model_keys=compaction_model_keys("openai", "gpt-5.2"),
        model_thresholds=thresholds,
    )
    assert resolved.policy.trigger_ratio == 0.92
    assert resolved.policy.target_ratio == 0.65
    # Blank/None keys in model_keys are ignored safely.
    assert compaction_model_keys(None, None) == ()
    resolved_bare = resolve_context_policy(
        capacity=_capacity(),
        model_keys=("", None, "gpt-5.2"),  # type: ignore[arg-type]
        model_thresholds=thresholds,
    )
    assert resolved_bare.policy.trigger_ratio == 0.85


def test_no_model_keys_skips_layer():
    resolved = resolve_context_policy(capacity=_capacity())
    assert resolved.policy.trigger_ratio == 0.80  # app default


def test_cross_layer_ratio_mix_degrades_to_layerless_resolution():
    # A valid partial conversation trigger-only override plus a valid per-model
    # entry can merge into a pair that violates the 0.15 hysteresis gap
    # (here 0.75/0.65). The layer is subordinate, so resolution must drop
    # it with a warning instead of raising through the send path.
    resolved = resolve_context_policy(
        capacity=_capacity(),
        conversation_overrides=ConsoleContextPolicyOverrides(trigger_ratio=0.75),
        model_keys=("gpt-5.2",),
        model_thresholds={"gpt-5.2": ModelCompactionThreshold(0.90, 0.65)},
    )
    assert resolved.policy.trigger_ratio == 0.75  # conversation intent preserved
    assert resolved.policy.target_ratio == 0.55  # layer dropped, app default


def test_cross_layer_ratio_mix_that_validates_keeps_layer():
    # The degrade path must fire only on an invalid merged pair: when the
    # cross-layer mix validates, the per-model layer still applies.
    resolved = resolve_context_policy(
        capacity=_capacity(),
        conversation_overrides=ConsoleContextPolicyOverrides(trigger_ratio=0.80),
        model_keys=("gpt-5.2",),
        model_thresholds={"gpt-5.2": ModelCompactionThreshold(0.90, 0.60)},
    )
    assert resolved.policy.trigger_ratio == 0.80  # conversation still wins
    assert resolved.policy.target_ratio == 0.60  # layer target applied
