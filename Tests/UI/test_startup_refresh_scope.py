"""TASK-34100.10 AC#7: the model-list consent names what would be contacted.

The "Check model lists online?" modal listed a fixed set of providers
("OpenAI, Anthropic, MistralAI, Moonshot, OpenRouter, QwenCloud, ZAI") on
every launch that asked, including right after Skip with nothing configured.
``startup_refresh_scope`` reports the providers the startup pass would really
fetch, split into keyed ones and OpenRouter's keyless public list, so the
question can name exactly those and is not asked when no provider has a key.
"""

from __future__ import annotations

import pytest

from Tests.LLM_Provider_Catalog.test_model_auto_refresh import _service
from tldw_chatbook.LLM_Provider_Catalog.local_llm_provider_catalog_service import (
    StartupRefreshScope,
)
from tldw_chatbook.LLM_Provider_Catalog.model_catalog_settings import (
    ModelCatalogSettings,
)
from tldw_chatbook.LLM_Provider_Catalog.model_discovery_contracts import (
    ModelDiscoveryResult,
)
from tldw_chatbook.LLM_Provider_Catalog.model_discovery_disk_cache import (
    ModelCatalogDiskStore,
)
from tldw_chatbook.LLM_Provider_Catalog.openai_compatible_model_discovery import (
    fingerprint_endpoint,
)

_SIX = ("OpenAI", "Anthropic", "MistralAI", "Moonshot", "OpenRouter", "ZAI")


def _recording_client(fetched: list[str]):
    async def client(**kwargs):
        fetched.append(kwargs["provider_list_key"])
        return ModelDiscoveryResult(
            provider=kwargs["provider"],
            provider_list_key=kwargs["provider_list_key"],
            endpoint_fingerprint=fingerprint_endpoint(kwargs["endpoint"]),
            status="success",
            models=(),
        )

    return client


def test_only_keyed_providers_are_keyed_and_openrouter_is_public() -> None:
    service = _service({}, [], environ={"OPENAI_API_KEY": "sk-test"})

    scope = service.startup_refresh_scope(
        catalog_settings=ModelCatalogSettings(), provider_list_keys=_SIX
    )

    assert scope == StartupRefreshScope(keyed=("OpenAI",), public=("OpenRouter",))


def test_no_key_anywhere_leaves_nothing_keyed() -> None:
    service = _service({}, [], environ={})

    scope = service.startup_refresh_scope(
        catalog_settings=ModelCatalogSettings(), provider_list_keys=_SIX
    )

    assert scope.keyed == ()


def test_a_provider_turned_off_for_refresh_is_left_out() -> None:
    service = _service({}, [], environ={"OPENAI_API_KEY": "sk-test"})

    scope = service.startup_refresh_scope(
        catalog_settings=ModelCatalogSettings(
            auto_refresh_disabled=frozenset({"openai", "openrouter"})
        ),
        provider_list_keys=_SIX,
    )

    assert scope == StartupRefreshScope()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("environ", "disabled"),
    [
        ({}, frozenset()),
        ({"OPENAI_API_KEY": "sk-test"}, frozenset()),
        ({"OPENAI_API_KEY": "sk-test", "ANTHROPIC_API_KEY": "sk-test"}, frozenset({"anthropic"})),
        (
            {
                "OPENAI_API_KEY": "sk",
                "ANTHROPIC_API_KEY": "sk",
                "MISTRAL_API_KEY": "sk",
                "MOONSHOT_API_KEY": "sk",
                "ZAI_API_KEY": "sk",
            },
            frozenset({"openrouter"}),
        ),
    ],
)
async def test_the_scope_is_exactly_what_a_forced_refresh_fetches(
    tmp_path, environ, disabled
) -> None:
    """Parity pin: one decision. The scope uses the refresh's own gates."""
    fetched: list[str] = []
    service = _service(
        {}, [], environ=environ, discovery_client=_recording_client(fetched)
    )
    settings = ModelCatalogSettings(auto_refresh_disabled=disabled)

    scope = service.startup_refresh_scope(
        catalog_settings=settings, provider_list_keys=_SIX
    )
    await service.refresh_stale_configured_providers(
        catalog_settings=settings,
        disk_store=ModelCatalogDiskStore(tmp_path / "cache.json"),
        provider_list_keys=_SIX,
        force=True,
    )

    assert sorted(scope.keyed + scope.public) == sorted(fetched)


def _every_auto_refresh_key_environ() -> dict[str, str]:
    """A key for every cloud list and every auto-refresh engine preset."""
    from tldw_chatbook.provider_registry import ENGINE_RECORDS

    environ = {
        "OPENAI_API_KEY": "sk",
        "ANTHROPIC_API_KEY": "sk",
        "MISTRAL_API_KEY": "sk",
        "MOONSHOT_API_KEY": "sk",
        "DASHSCOPE_API_KEY": "sk",
        "ZAI_API_KEY": "sk",
    }
    for record in ENGINE_RECORDS:
        if record.auto_refresh and record.api_key_env_var:
            environ[record.api_key_env_var] = "sk"
    return environ


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "environ",
    [{}, {"DASHSCOPE_API_KEY": "sk"}, _every_auto_refresh_key_environ()],
    ids=["no-keys", "qwencloud-only", "every-key"],
)
async def test_the_scope_matches_a_forced_refresh_over_the_app_default_list(
    tmp_path, environ
) -> None:
    """Review r1 (TEV-g02-07): parity over ``AUTO_REFRESH_PROVIDER_LIST_KEYS``.

    Both calls take the app's own default list (QwenCloud and the engine
    presets with ``auto_refresh``), not the hand-picked six above.
    """
    from tldw_chatbook.LLM_Provider_Catalog.model_catalog_settings import (
        AUTO_REFRESH_PROVIDER_LIST_KEYS,
    )

    fetched: list[str] = []
    service = _service(
        {},
        [],
        environ=environ,
        discovery_client=_recording_client(fetched),
        catalog_loader=lambda: {k: ["saved-1"] for k in AUTO_REFRESH_PROVIDER_LIST_KEYS},
    )
    settings = ModelCatalogSettings()

    scope = service.startup_refresh_scope(catalog_settings=settings)
    await service.refresh_stale_configured_providers(
        catalog_settings=settings,
        disk_store=ModelCatalogDiskStore(tmp_path / "cache.json"),
        force=True,
    )

    assert sorted(scope.keyed + scope.public) == sorted(fetched)
    if environ:
        assert "QwenCloud" in scope.keyed, scope
