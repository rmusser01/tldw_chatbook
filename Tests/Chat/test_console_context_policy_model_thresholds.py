# Tests/Chat/test_console_context_policy_model_thresholds.py
"""TASK-38575: per-model threshold layer — isolation, ordering, key forms."""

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


def test_cross_layer_ratio_mix_degrades_to_layerless_resolution():
    # A valid partial global trigger-only override plus a valid per-model
    # entry can merge into a pair that violates the 0.15 hysteresis gap
    # (here 0.75/0.65). The layer is subordinate, so resolution must drop
    # it with a warning instead of raising through the send path.
    resolved = resolve_context_policy(
        capacity=_capacity(),
        global_overrides=ConsoleContextPolicyOverrides(trigger_ratio=0.75),
        model_keys=("gpt-5.2",),
        model_thresholds={"gpt-5.2": ModelCompactionThreshold(0.90, 0.65)},
    )
    assert resolved.policy.trigger_ratio == 0.75  # global intent preserved
    assert resolved.policy.target_ratio == 0.55  # layer dropped, app default


def test_cross_layer_ratio_mix_that_validates_keeps_layer():
    # The degrade path must fire only on an invalid merged pair: when the
    # cross-layer mix validates, the per-model layer still applies.
    resolved = resolve_context_policy(
        capacity=_capacity(),
        global_overrides=ConsoleContextPolicyOverrides(trigger_ratio=0.80),
        model_keys=("gpt-5.2",),
        model_thresholds={"gpt-5.2": ModelCompactionThreshold(0.90, 0.60)},
    )
    assert resolved.policy.trigger_ratio == 0.80  # global still wins
    assert resolved.policy.target_ratio == 0.60  # layer target applied
