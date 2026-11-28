"""TASK-34100.7 AC#1 / TASK-26837: the provider save without a default model.

Skipping first-run setup's Model step saves the connection Provider staged
(its key and endpoint) under ``[api_settings.<provider>]`` and leaves
``[chat_defaults]`` and the provider's remembered model alone. These pin the
credential-only mutation and the secret-free config observations the wizard
binds its writes to (TASK-34100.2.5: a later write is checked against the
config the wizard's own write produced, not the one it saw before).
"""

from __future__ import annotations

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


def test_a_mutation_without_chat_defaults_may_not_write_a_model():
    """The validator, not only the builder: a hand-made mutation is refused."""
    with pytest.raises(ValueError):
        ProviderSetupMutation(
            section_values=MappingProxyType(
                {
                    "api_settings.llama_cpp": MappingProxyType(
                        {
                            "model": "sneaked-in",
                            "api_url": "http://127.0.0.1:9099",
                            "credential_source": "none",
                        }
                    ),
                    "provider_setup.confirmed": MappingProxyType({"llama_cpp": True}),
                }
            ),
            delete_keys=MappingProxyType(
                {"api_settings.llama_cpp": ("api_key", "api_key_env_var")}
            ),
            semantic_identity=None,
        )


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
    persistence.bind_provider_credential_precondition(
        mutation,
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


def test_a_precondition_binds_only_to_a_credential_only_mutation():
    full = build_provider_setup_mutation(_draft(model="model-a"), _TEMPLATE)
    with pytest.raises(ValueError):
        persistence.bind_provider_credential_precondition(
            full,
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
