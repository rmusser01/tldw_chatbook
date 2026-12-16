"""TASK-18803: Moonshot and Z.ai per-model request-capability predicates.

The chat request builders used to gate ``reasoning_effort`` on exact model-id
literals (``kimi-k3``, ``glm-5.2``) and Moonshot sampling params on a frozen
``moonshot-v1-`` prefix -- the same staleness mechanism TASK-18414/18802
removed for Anthropic and OpenAI. These tests pin the replacement predicates'
family boundaries.

Moonshot rows are probe-verified against api.moonshot.ai (2026-08-20, real
key -- chatcmpl ids in the predicate docstrings/comments in
``model_capabilities.py``). No Z.ai key exists in this repo, so the GLM rows
pin the conservative version-floor liberalisation of the old exact-id pin,
not wire behavior.
"""

import pytest

from tldw_chatbook.model_capabilities import (
    ModelCapabilities,
    deepseek_model_thinks_by_default,
    moonshot_model_rejects_sampling_params,
    moonshot_model_requires_min_temperature_for_multiple_choices,
    moonshot_model_returns_reasoning_content,
    moonshot_model_supports_reasoning_effort,
    resolve_deepseek_effective_model,
    zai_model_supports_reasoning_effort,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "model",
    [
        "kimi-k3",
        "kimi-k3-turbo",  # release-day suffix: the old literal pin rejected it
        "kimi-k4",
        "kimi-k2.5",
        "kimi-k2.6",
        "kimi-k2.7-code",
        "kimi-k2.7-code-highspeed",
        "KIMI-K3",
        "moonshot/kimi-k3",
    ],
)
def test_moonshot_versioned_kimi_rejects_sampling_and_supports_effort(model):
    assert moonshot_model_rejects_sampling_params(model) is True
    assert moonshot_model_supports_reasoning_effort(model) is True


@pytest.mark.parametrize("model", ["kimi-latest", "kimi", "kimi-thinking-preview"])
def test_moonshot_unversioned_kimi_supports_effort_but_accepts_sampling(model):
    # kimi-latest + the full sampling set answered 200 on the wire
    # (chatcmpl-6a872b9816ceb0c0ae780b1e); it must not be treated as a
    # sampling-rejecting reasoning id.
    assert moonshot_model_supports_reasoning_effort(model) is True
    assert moonshot_model_rejects_sampling_params(model) is False


@pytest.mark.parametrize(
    "model",
    [
        "moonshot-v1-8k",
        "moonshot-v1-32k",
        "moonshot-v1-128k",
        "moonshot-v1-auto",
        "moonshot-v1-8k-vision-preview",
        "kimiko-7b",  # boundary: 'kimi' must not match inside a longer word
        "kimik3",
        "",
        None,
        42,
    ],
)
def test_moonshot_legacy_and_lookalikes_never_match_kimi_series(model):
    assert moonshot_model_supports_reasoning_effort(model) is False
    assert moonshot_model_rejects_sampling_params(model) is False


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("moonshot-v1-8k", True),
        ("moonshot-v1-32k", True),
        ("moonshot-v1-auto", True),
        ("moonshot-v1-8k-vision-preview", True),
        ("moonshot/moonshot-v1-8k", True),
        ("kimi-k3", False),
        ("kimi-latest", False),
        ("moonshot-v2-8k", False),
        ("moonshot-v10-8k", False),  # v1 must sit at a token boundary
        (None, False),
    ],
)
def test_moonshot_min_temperature_interplay_is_v1_family_only(model, expected):
    assert (
        moonshot_model_requires_min_temperature_for_multiple_choices(model) is expected
    )


@pytest.mark.parametrize(
    "model",
    [
        "glm-5.2",
        "glm-5.2-air",  # release-day suffix: the old literal pin rejected it
        "glm-5.3",
        "glm-5.10",
        "glm-6",
        "glm-6.1",
        "GLM-5.2",
        "zai/glm-5.2",
    ],
)
def test_zai_glm_at_or_above_floor_supports_reasoning_effort(model):
    assert zai_model_supports_reasoning_effort(model) is True


@pytest.mark.parametrize(
    "model",
    [
        "glm-5",  # below the 5.2 floor: keeps the historical rejection
        "glm-5.1",
        "glm-4.6",
        "glm-4.5-air",
        "glm-5x",  # version must sit at a token boundary
        "glmnet-5.2",
        "",
        None,
        42,
    ],
)
def test_zai_below_floor_or_lookalikes_never_match(model):
    assert zai_model_supports_reasoning_effort(model) is False


@pytest.mark.parametrize(
    "model",
    [
        "kimi-k3",
        "kimi-k3-turbo",  # release-day suffix: the old literal pin missed it
        "kimi-k4",
        "kimi-k2.5",
        "kimi-k2.6",
        "kimi-k2.7-code",
        "kimi-k2.7-code-highspeed",
        "KIMI-K3",
        "moonshot/kimi-k3",
    ],
)
def test_moonshot_versioned_kimi_returns_reasoning_content(model):
    """TASK-19170 probes: every versioned kimi id answered with
    reasoning_content, with and without reasoning_effort (chatcmpl ids in the
    predicate docstring)."""
    assert moonshot_model_returns_reasoning_content(model) is True


@pytest.mark.parametrize(
    "model",
    [
        # kimi-latest accepts reasoning_effort on the wire (TASK-18803) but
        # returned NO reasoning_content (chatcmpl-6a8768a616ceb0c0ae780f2c) --
        # the response-side family is narrower than the request-side one.
        "kimi-latest",
        "kimi",
        "kimi-thinking-preview",
        "moonshot-v1-8k",
        "moonshot-v1-auto",
        "kimiko-7b",
        "kimik3",
        "",
        None,
        42,
    ],
)
def test_moonshot_unversioned_and_lookalikes_do_not_return_reasoning_content(model):
    assert moonshot_model_returns_reasoning_content(model) is False


def test_moonshot_response_side_family_is_narrower_than_request_side():
    """kimi-latest: reasoning_effort accepted (18803) but no reasoning_content
    returned (19170) -- the two predicates must be allowed to disagree."""
    assert moonshot_model_supports_reasoning_effort("kimi-latest") is True
    assert moonshot_model_returns_reasoning_content("kimi-latest") is False


def test_chat_predicates_survive_a_user_configured_capability_table():
    """Request-validity facts must not be reachable from the user-overridable
    capability tables (same design rule TASK-18414/18802 pinned)."""
    ModelCapabilities(
        config={
            "models": {
                "kimi-k3": {"supports_reasoning_effort": False},
                "glm-5.2": {"supports_reasoning_effort": False},
            },
            "patterns": {},
        }
    )
    assert moonshot_model_supports_reasoning_effort("kimi-k3") is True
    assert moonshot_model_rejects_sampling_params("kimi-k3") is True
    assert moonshot_model_returns_reasoning_content("kimi-k3") is True
    assert zai_model_supports_reasoning_effort("glm-5.2") is True


# --- TASK-21515: DeepSeek reasoning-typed completion budgets ----------------
#
# The DeepSeek handler has no reasoning-effort parameter and passes
# ``max_tokens`` straight as the whole, reasoning-inclusive completion
# budget, so a reasoning-typed default model can spend a plain budget
# entirely on thinking and return an empty completion. These tests pin the
# family boundary the budget widening gates on.


@pytest.mark.parametrize(
    "model",
    [
        "deepseek-v4-flash",  # the config default that reproduced TASK-21515
        "deepseek-v4-pro",
        "deepseek-v4",
        "deepseek-v4.1",
        "DeepSeek-V4-Flash",
        "deepseek-reasoner",
        "deepseek-reasoner-v2",
        "deepseek/deepseek-v4-flash",
    ],
)
def test_deepseek_reasoning_typed_families_think_by_default(model):
    assert deepseek_model_thinks_by_default(model) is True


@pytest.mark.parametrize(
    "model",
    [
        # Live-verified during the TASK-21515 incident: deepseek-chat
        # completes the same briefing prompt within the plain budget.
        "deepseek-chat",
        "deepseek-chat-v3-0324",
        "deepseek-v40",  # version must sit at a token boundary
        "deepseek-coder",
        "not-deepseek-v4-flash",
        "",
        None,
        42,
    ],
)
def test_deepseek_non_reasoning_and_lookalikes_do_not_match(model):
    assert deepseek_model_thinks_by_default(model) is False


# --- Qodo #7/#8: the configured-default resolver the budget gates call --------
#
# A `model=None` DeepSeek call runs the handler's configured default, so the
# gates must resolve it the same way `chat_with_deepseek` does instead of
# testing the literal None.


class _Snapshot:
    """Minimal stand-in for `RuntimeConfigSnapshot` (a `.values` mapping)."""

    def __init__(self, values):
        self.values = values


def _patch_deepseek_config(monkeypatch, model):
    from tldw_chatbook import config as config_module

    monkeypatch.setattr(
        config_module,
        "get_runtime_config_snapshot",
        lambda: _Snapshot(
            {"api_settings": {"deepseek": {} if model is _UNSET else {"model": model}}}
        ),
    )


_UNSET = object()


@pytest.mark.parametrize(
    "model", ["deepseek-reasoner", "deepseek-chat", "  deepseek-chat  "]
)
def test_resolve_deepseek_effective_model_passes_explicit_models_through(model):
    # An explicit model is returned VERBATIM -- overrides must win over both
    # the config default and the terminal fallback, whatever they hold.
    assert resolve_deepseek_effective_model(model) == model


def test_resolve_deepseek_effective_model_uses_the_configured_default(monkeypatch):
    _patch_deepseek_config(monkeypatch, "deepseek-chat")
    assert resolve_deepseek_effective_model(None) == "deepseek-chat"


def test_resolve_deepseek_effective_model_falls_back_to_deepseek_v4_flash(monkeypatch):
    # No [api_settings.deepseek].model: the chain ends at the same terminal
    # default `chat_with_deepseek` uses, which is reasoning-typed.
    _patch_deepseek_config(monkeypatch, _UNSET)
    resolved = resolve_deepseek_effective_model(None)
    assert resolved == "deepseek-v4-flash"
    assert deepseek_model_thinks_by_default(resolved) is True


def test_resolve_deepseek_effective_model_blank_config_model_is_none(monkeypatch):
    _patch_deepseek_config(monkeypatch, "")
    assert resolve_deepseek_effective_model(None) is None
    assert deepseek_model_thinks_by_default(None) is False


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        # TASK-34100.28 code review (IMPORTANT 1): families whose chat
        # template reasons before every answer, with no switch to turn it off.
        ("deepseek-r1", True),
        ("deepseek/deepseek-r1", True),
        ("deepseek/deepseek-r1-0528", True),
        ("deepseek-r1:7b", True),
        ("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", True),
        ("DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf", True),
        ("/models/DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf", True),
        ("qwq-32b", True),
        ("qwen/qwq-32b", True),
        ("qwq:32b", True),
        ("moonshotai/kimi-k2-thinking", True),
        ("Kimi-K2-Thinking-Q2_K.gguf", True),
        ("Qwen/Qwen3-235B-A22B-Thinking-2507", True),
        # Lookalikes and switchable or plain families.
        ("deepseek-chat", False),
        ("deepseek-r10", False),
        ("qwen2.5-0.5b-instruct-q4_k_m.gguf", False),
        ("qwen3-8b", False),
        ("kimi-k2-instruct", False),
        ("deepseek-v3.1-non-thinking", False),
        # Re-review (Minor 3): names that turn thinking off.
        ("glm-4.5-air-no-thinking", False),
        ("foo-no_thinking", False),
        ("foo-non_thinking", False),
        ("qwen3-8b-thinking-off", False),
        ("foo-thinking_off", False),
        ("foo-thinking-disabled", False),
        ("foo-thinking_disabled", False),
        ("Qwen3-8B-Thinking-Off-Q4_K_M.gguf", False),
        ("thinkingmachine-7b", False),
        ("", False),
        (None, False),
    ],
)
def test_always_reasoning_families(model, expected):
    from tldw_chatbook.model_capabilities import model_always_reasons

    assert model_always_reasons(model) is expected


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("gemini-2.5-pro", True),
        ("gemini-2.5-flash", True),
        ("gemini-2.5-flash-preview-05-20", True),
        ("google/gemini-2.5-pro", True),
        ("models/gemini-2.5-flash", True),
        ("gemini-2.5-flash-lite", False),
        ("gemini-2.5-flash-image", False),
        # Re-review (Minor 4): non-chat variants.
        ("gemini-2.5-flash-preview-tts", False),
        ("gemini-2.5-pro-preview-tts", False),
        ("gemini-2.5-flash-native-audio-preview-09-2025", False),
        ("gemini-2.5-flash-image-preview", False),
        ("gemini-2.5-flash-live-preview", False),
        ("gemini-2.0-flash", False),
        # Live, gemini-3.8-flash replied within a 256 cap (TASK-34100.28,
        # evidence g21v6-vr2-google): not this family.
        ("gemini-3.8-flash", False),
        ("gemini-2.50-pro", False),
        (None, False),
    ],
)
def test_gemini_families_that_think_inside_the_output_cap(model, expected):
    from tldw_chatbook.model_capabilities import (
        google_model_thinks_inside_output_cap,
    )

    assert google_model_thinks_inside_output_cap(model) is expected
