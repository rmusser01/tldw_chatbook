"""TASK-34100.7 AC#1 / TASK-26837: the provider save without a default model.

Skipping first-run setup's Model step saves the connection Provider staged
(its key and endpoint) under ``[api_settings.<provider>]`` and leaves
``[chat_defaults]`` and the provider's remembered model alone. These pin the
credential-only mutation and the secret-free config observations the wizard
binds its writes to (TASK-34100.2.5: a later write is checked against the
config the wizard's own write produced, not the one it saw before).
"""

from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType

import pytest

from tldw_chatbook import config as config_module
from tldw_chatbook.Chat import provider_setup_persistence as persistence
from tldw_chatbook.Chat.provider_setup_persistence import (
    ProviderSetupDraft,
    ProviderSetupMutation,
    build_provider_setup_mutation,
    persist_provider_setup,
)
from tldw_chatbook.config import ConfigMutationResult

_KEY = "credential-only-secret-canary"
_TEMPLATE = {
    "api_settings": {
        "llama_cpp": {"api_url": "http://localhost:8080", "model": "template-model"},
        "openai": {"model": "gpt-5.6-terra"},
    },
    "chat_defaults": {"provider": "OpenAI", "model": "gpt-5.6-terra"},
}


def _draft(**overrides) -> ProviderSetupDraft:
    values = {
        "provider": "llama_cpp",
        "model": "",
        "endpoint": "http://127.0.0.1:9099",
        "credential_source": "draft",
        "credential_revision": 3,
        "draft_generation": 0,
        "credential_value": _KEY,
    }
    values.update(overrides)
    return ProviderSetupDraft(**values)


def test_a_credential_only_mutation_writes_the_connection_and_never_the_default():
    mutation = build_provider_setup_mutation(_draft(), _TEMPLATE, credential_only=True)

    assert "chat_defaults" not in mutation.section_values
    assert "chat_defaults" not in mutation.delete_keys
    provider = dict(mutation.section_values["api_settings.llama_cpp"])
    assert provider == {
        "api_url": "http://127.0.0.1:9099",
        "api_key": _KEY,
        "credential_source": "stored",
    }
    assert "model" not in provider
    assert dict(mutation.section_values["provider_setup.confirmed"]) == {
        "llama_cpp": True
    }
    assert _KEY not in repr(mutation)


def test_a_keyless_local_server_saves_its_endpoint_only():
    mutation = build_provider_setup_mutation(
        _draft(credential_source="none", credential_value=None),
        _TEMPLATE,
        credential_only=True,
    )

    assert dict(mutation.section_values["api_settings.llama_cpp"]) == {
        "api_url": "http://127.0.0.1:9099",
        "credential_source": "none",
    }
    assert set(mutation.delete_keys["api_settings.llama_cpp"]) == {
        "api_key",
        "api_key_env_var",
    }


def test_a_credential_only_save_refuses_a_model():
    with pytest.raises(ValueError):
        build_provider_setup_mutation(
            _draft(model="model-a"), _TEMPLATE, credential_only=True
        )


def _rebuilt(issued: ProviderSetupMutation, provider_values: dict) -> ProviderSetupMutation:
    """``issued`` built again by hand with other provider values (not issued)."""
    return ProviderSetupMutation(
        section_values=MappingProxyType(
            {
                **issued.section_values,
                "api_settings.llama_cpp": MappingProxyType(provider_values),
            }
        ),
        delete_keys=issued.delete_keys,
        semantic_identity=issued.semantic_identity,
        environment_records=issued.environment_records,
    )


def test_a_mutation_without_chat_defaults_may_not_write_a_model():
    """The validator, not only the builder: a hand-made credential-only
    mutation that also writes the provider's model is refused.

    Review r1 F1: the first version built its mutation with no semantic
    identity, so it was refused for that ('identity is invalid') with or
    without the model key, and passed on base too.
    """
    issued = build_provider_setup_mutation(_draft(), _TEMPLATE, credential_only=True)
    provider = dict(issued.section_values["api_settings.llama_cpp"])

    _rebuilt(issued, provider)  # control: the same shape without a model is valid
    with pytest.raises(ValueError, match=r"^Provider setup mutation is invalid\.$"):
        _rebuilt(issued, {**provider, "model": "sneaked-in"})


def test_a_claude_sign_in_with_no_endpoint_has_nothing_to_save():
    """Review r1-01: a credential-only save for an unchanged Claude
    subscription with no endpoint writes no value at all, so the builder
    says so instead of issuing an empty mutation the validator refuses."""
    draft = ProviderSetupDraft(
        provider="anthropic",
        model="",
        endpoint="",
        credential_source="none",
        credential_revision=1,
        draft_generation=0,
    )
    signed_in = {"api_settings": {"anthropic": {"auth_source": "claude_subscription"}}}

    with pytest.raises(persistence.ProviderSetupNothingToSave):
        build_provider_setup_mutation(
            draft, signed_in, preserve_credentials=True, credential_only=True
        )
    # With a model there is always something to write.
    full = build_provider_setup_mutation(
        replace(draft, model="claude-model"), signed_in, preserve_credentials=True
    )
    assert dict(full.section_values["chat_defaults"])["model"] == "claude-model"


def _snapshot(generation: int, values: dict) -> config_module.AtomicConfigSnapshot:
    return config_module.AtomicConfigSnapshot(generation, values)


def test_a_credential_only_save_checks_its_bound_precondition(monkeypatch):
    before = _snapshot(5, _TEMPLATE)
    moved = _snapshot(
        6,
        {
            **_TEMPLATE,
            "api_settings": {
                **_TEMPLATE["api_settings"],
                "llama_cpp": {"api_url": "http://elsewhere:8080", "model": "x"},
            },
        },
    )
    mutation = build_provider_setup_mutation(_draft(), before.values, credential_only=True)
    guard = persistence.ProviderSetupWriteGuard()
    persistence.bind_provider_credential_precondition(
        mutation,
        guard=guard,
        expectation=guard.arm_credential_only(),
        precondition=persistence.capture_provider_setup_precondition(
            before, provider="llama_cpp"
        ),
    )
    seen: list[dict] = []

    def writer(values, *, locked_snapshot_precondition=None, **_kwargs):
        seen.append(dict(values))
        assert locked_snapshot_precondition(before) is True
        assert locked_snapshot_precondition(moved) is False
        return ConfigMutationResult(True, True, None)

    monkeypatch.setattr(persistence, "apply_settings_mutation_to_cli_config", writer)

    assert persist_provider_setup(mutation).fully_applied is True
    assert len(seen) == 1 and "chat_defaults" not in seen[0]


def test_a_fenced_credential_only_save_is_refused(monkeypatch):
    """Review r1-03: a save with a model is fenced by the wizard's write
    guard (a rotated credential or a cleanup invalidates it while the write
    is queued). The save without a model bound no guard, so a fenced skip
    still landed."""
    before = _snapshot(5, _TEMPLATE)
    mutation = build_provider_setup_mutation(_draft(), before.values, credential_only=True)
    guard = persistence.ProviderSetupWriteGuard()
    persistence.bind_provider_credential_precondition(
        mutation,
        guard=guard,
        expectation=guard.arm_credential_only(),
        precondition=persistence.capture_provider_setup_precondition(
            before, provider="llama_cpp"
        ),
    )
    guard.invalidate()
    verdicts: list[bool] = []

    def writer(values, *, locked_snapshot_precondition=None, **_kwargs):
        verdicts.append(locked_snapshot_precondition(before))
        return ConfigMutationResult(False, False, None)

    monkeypatch.setattr(persistence, "apply_settings_mutation_to_cli_config", writer)

    persist_provider_setup(mutation)
    assert verdicts == [False]


def test_a_precondition_binds_only_to_a_credential_only_mutation():
    full = build_provider_setup_mutation(_draft(model="model-a"), _TEMPLATE)
    guard = persistence.ProviderSetupWriteGuard()
    with pytest.raises(ValueError):
        persistence.bind_provider_credential_precondition(
            full,
            guard=guard,
            expectation=guard.arm_credential_only(),
            precondition=persistence.capture_provider_setup_precondition(
                _snapshot(1, _TEMPLATE), provider="llama_cpp"
            ),
        )


@pytest.mark.parametrize("credential_only", [False, True])
def test_the_projected_precondition_is_the_config_the_write_produces(credential_only):
    """TASK-34100.2.5: the baseline a later write is checked against."""
    before = _snapshot(9, _TEMPLATE)
    mutation = build_provider_setup_mutation(
        _draft(model="" if credential_only else "model-a"),
        before.values,
        credential_only=credential_only,
    )
    baseline = persistence.project_provider_setup_precondition(before, mutation=mutation)
    after_provider = {
        "api_url": "http://127.0.0.1:9099",
        "api_key": _KEY,
        "credential_source": "stored",
        "model": "template-model" if credential_only else "model-a",
    }
    after = _snapshot(
        10,
        {
            "api_settings": {**_TEMPLATE["api_settings"], "llama_cpp": after_provider},
            "chat_defaults": (
                _TEMPLATE["chat_defaults"]
                if credential_only
                else {"provider": "llama_cpp", "model": "model-a"}
            ),
            "provider_setup": {"confirmed": {"llama_cpp": True}},
        },
    )
    changed_key = _snapshot(
        11,
        {
            **after.values,
            "api_settings": {
                **after.values["api_settings"],
                "llama_cpp": {**after_provider, "api_key": "another-key"},
            },
        },
    )

    assert baseline.config_generation == 9
    assert persistence.provider_setup_precondition_matches_snapshot(baseline, after)
    assert not persistence.provider_setup_precondition_matches_snapshot(
        baseline, before
    )
    assert not persistence.provider_setup_precondition_matches_snapshot(
        baseline, changed_key
    )
    assert _KEY not in repr(baseline)
