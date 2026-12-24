"""Local Chatbook-owned LLM provider/model catalog adapter."""

from __future__ import annotations

import asyncio

from tldw_chatbook.LLM_Calls import recovery_review as _provider_recovery

import os
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from loguru import logger

from tldw_chatbook.Provider_Contract import ChatConfigurationError
from tldw_chatbook.Chat.console_provider_endpoints import (
    ADAPTER_ONLY_ENDPOINT_KEYS,
    effective_provider_endpoint,
    first_configured_endpoint,
    mlx_endpoint,
)
from tldw_chatbook.Chat.provider_readiness import (
    configured_provider_credential_source,
    configured_workspace_base_url,
    get_provider_readiness,
    provider_config_key,
    resolve_provider_credential,
)
from tldw_chatbook.LLM_Provider_Catalog.model_auto_refresh import (
    ProviderRefreshOutcome,
    RefreshReport,
)
from tldw_chatbook.LLM_Provider_Catalog.model_catalog_settings import (
    AUTO_REFRESH_PROVIDER_LIST_KEYS,
    SELECTOR_MERGE_CAP,
    ModelCatalogSettings,
)
from tldw_chatbook.LLM_Provider_Catalog.model_discovery_cache import ModelDiscoveryCache
from tldw_chatbook.LLM_Provider_Catalog.model_discovery_contracts import (
    DiscoveredModel,
    MergedModelEntry,
    ModelDiscoveryError,
    ModelDiscoveryResult,
    PersistenceResult,
)
from tldw_chatbook.LLM_Provider_Catalog.model_discovery_disk_cache import (
    ModelCatalogDiskStore,
)
from tldw_chatbook.LLM_Provider_Catalog.model_discovery_merge import (
    CapabilityResolver,
    merge_saved_and_discovered_models,
)
from tldw_chatbook.LLM_Provider_Catalog.model_discovery_persistence import (
    SaveCallback,
    persist_discovered_models_to_settings,
)
from tldw_chatbook.LLM_Provider_Catalog.model_discovery_provider_identity import (
    resolve_provider_list_key,
)
from tldw_chatbook.LLM_Provider_Catalog.openai_compatible_model_discovery import (
    KOBOLDCPP_ENDPOINT_HINT,
    build_models_url,
    contract_refusal_reason,
    discover_openai_compatible_models,
    fingerprint_endpoint,
    supports_openai_compatible_model_discovery,
)
from tldw_chatbook.LLM_Calls.moonshot import resolve_moonshot_request
from tldw_chatbook.LLM_Calls.zai import resolve_zai_request
from tldw_chatbook.Utils.input_validation import validate_url
from tldw_chatbook.provider_registry import RECORDS_BY_KEY

from ..config import (
    LOCAL_PROVIDERS,
    ProviderSettingsError,
    get_cli_providers_and_models,
    load_settings,
    provider_settings_for_key,
)


DiscoveryClient = Callable[..., Awaitable[ModelDiscoveryResult]]
SettingsLoader = Callable[[], Mapping[str, Any]]
# Providers whose endpoint+credential resolve through their exact hosted-send
# resolver instead of generic api_settings endpoint echo. databricks is the
# engine-driven member (ADR-179): its record preset resolves the workspace
# host (appending the /openai/v1 suffix) and the DATABRICKS-token credential
# exactly the chat path's engine handler does.
_STRICT_HOSTED_PROVIDER_KEYS = frozenset({"moonshot", "zai"}) | {
    key for key, record in RECORDS_BY_KEY.items() if record.engine_driven
}


def _record_key_check_verdict(
    provider_key: str, api_key: str | None, result: ModelDiscoveryResult
) -> None:
    """Hand a key check's verdict to Console readiness (TASK-34100.2 review F4).

    Setup's authenticated check rejected an OpenRouter key while the Console
    header read 'Ready · not tested' until a send came back 401. Every key
    check (setup, Settings 't', the startup refresh) runs through
    ``discover_models``, so its verdict is recorded here: a 401 rejects the
    key; a listing that proves the key (an authenticated listing, or a public
    one whose key check passed) clears a rejection. Anything else -- a 403, a
    5xx, a network failure, a public list that proves nothing -- records
    nothing.
    """
    if not api_key:
        return
    error = result.error
    rejected = (
        result.status == "error"
        and error is not None
        and error.kind == "missing_credentials"
        and error.category == "unauthorized"
    )
    if not rejected and result.status != "success":
        return
    from tldw_chatbook.Chat.console_session_settings import CONSOLE_SEND_OUTCOMES
    from tldw_chatbook.Chat.provider_test_evidence import (
        PUBLIC_MODEL_LISTING_PROVIDER_KEYS,
    )

    if (
        not rejected
        and provider_key in PUBLIC_MODEL_LISTING_PROVIDER_KEYS
        and result.key_verified is not True
    ):
        return
    try:
        CONSOLE_SEND_OUTCOMES.record_key_check(provider_key, api_key, rejected=rejected)
    except Exception:  # noqa: BLE001 - readiness bookkeeping never fails discovery
        logger.debug("provider_key_check_verdict_record_failed")


@dataclass(frozen=True)
class StartupRefreshScope:
    """The providers a startup model-list pass would fetch (TASK-34100.10 AC#7).

    Attributes:
        keyed: List keys fetched with the user's API key.
        public: List keys fetched without a key (OpenRouter's public list).
    """

    keyed: tuple[str, ...] = ()
    public: tuple[str, ...] = ()


class LocalLLMProviderCatalogService:
    """Expose local provider/model settings without coupling them to server state."""

    def __init__(
        self,
        *,
        provider_catalog_loader: Callable[[], dict[str, list[str]]] | None = None,
        local_provider_names: set[str] | None = None,
        default_provider: str | None = None,
        policy_enforcer: Any | None = None,
        settings_loader: SettingsLoader | None = None,
        discovery_cache: ModelDiscoveryCache | None = None,
        discovery_client: DiscoveryClient | None = None,
        save_discovered_models_callback: SaveCallback | None = None,
        capability_resolver: CapabilityResolver | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        self.provider_catalog_loader = (
            provider_catalog_loader or get_cli_providers_and_models
        )
        self.local_provider_names = set(local_provider_names or LOCAL_PROVIDERS)
        self.default_provider = default_provider
        self.policy_enforcer = policy_enforcer
        self.settings_loader = settings_loader or load_settings
        self.discovery_cache = discovery_cache or ModelDiscoveryCache()
        self.discovery_client = discovery_client or discover_openai_compatible_models
        self.save_discovered_models_callback = save_discovered_models_callback
        self.capability_resolver = capability_resolver
        self.environ = environ if environ is not None else os.environ

    def _enforce(self, action_id: str) -> None:
        if self.policy_enforcer is None:
            return
        require_allowed = getattr(self.policy_enforcer, "require_allowed", None)
        if callable(require_allowed):
            require_allowed(action_id=action_id)

    def _catalog(self) -> dict[str, list[str]]:
        catalog = self.provider_catalog_loader()
        valid_catalog: dict[str, list[str]] = {}
        for provider, models in (catalog or {}).items():
            if not isinstance(provider, str) or not isinstance(models, list):
                continue
            valid_catalog[provider] = [
                str(model) for model in models if isinstance(model, str)
            ]
        return valid_catalog

    def _provider_type(self, provider_name: str) -> str:
        return (
            "local_runtime"
            if provider_name in self.local_provider_names
            else "remote_api"
        )

    def _provider_record(self, provider_name: str, models: list[str]) -> dict[str, Any]:
        models_info = [self._model_record(provider_name, model) for model in models]
        return {
            "name": provider_name,
            "display_name": provider_name.replace("_", " ").replace("-", " ").title(),
            "models": list(models),
            "models_info": models_info,
            "type": self._provider_type(provider_name),
            "provider_type": self._provider_type(provider_name),
            "default_model": models[0] if models else None,
            "is_configured": True,
            "endpoint_only": self._provider_type(provider_name) == "local_runtime",
            "availability": "configured",
            "capabilities": {"chat": True},
        }

    @staticmethod
    def _model_record(provider_name: str, model_name: str) -> dict[str, Any]:
        model_id = f"{provider_name}/{model_name}"
        return {
            "id": model_id,
            "name": model_name,
            "provider": provider_name,
            "type": "chat",
            "deprecated": False,
            "tokenizer_available": None,
        }

    @staticmethod
    def _matches_filter(value: str | None, expected: str | list[str] | None) -> bool:
        if expected is None:
            return True
        expected_values = {expected} if isinstance(expected, str) else set(expected)
        return value in expected_values

    def _settings(self) -> Mapping[str, Any]:
        loaded_settings = self.settings_loader()
        return loaded_settings if isinstance(loaded_settings, Mapping) else {}

    @staticmethod
    def _provider_settings_matches(
        settings: Mapping[str, Any] | None,
        provider_key: str,
    ) -> tuple[Mapping[str, Any], ...]:
        if not isinstance(settings, Mapping):
            return ()
        api_settings = settings.get("api_settings", {})
        if not isinstance(api_settings, Mapping):
            return ()
        matches: list[Mapping[str, Any]] = []
        for configured_provider, configured_values in api_settings.items():
            if provider_config_key(str(configured_provider)) != provider_key:
                continue
            matches.append(
                configured_values if isinstance(configured_values, Mapping) else {}
            )
        return tuple(matches)

    @classmethod
    def _provider_settings_for_key(
        cls,
        settings: Mapping[str, Any] | None,
        provider_key: str,
    ) -> Mapping[str, Any]:
        if provider_key in {"qwencloud", *_STRICT_HOSTED_PROVIDER_KEYS}:
            api_settings = (
                settings.get("api_settings", {})
                if isinstance(settings, Mapping)
                else {}
            )
            return provider_settings_for_key(api_settings, provider_key)
        matches = cls._provider_settings_matches(settings, provider_key)
        return matches[0] if len(matches) == 1 else {}

    @classmethod
    def _has_ambiguous_provider_settings(
        cls,
        settings: Mapping[str, Any] | None,
        provider_key: str,
    ) -> bool:
        if provider_key == "qwencloud":
            return False
        return len(cls._provider_settings_matches(settings, provider_key)) > 1

    @staticmethod
    def _valid_text(value: object) -> str | None:
        if not isinstance(value, str):
            return None
        stripped = value.strip()
        return stripped or None

    @classmethod
    def _endpoint_from_provider_settings(
        cls, provider_settings: Mapping[str, Any]
    ) -> str | None:
        return first_configured_endpoint(provider_settings)

    @staticmethod
    def _combined_hosted_settings(
        saved_settings: Mapping[str, Any],
        staged_settings: Mapping[str, Any] | None,
        provider_key: str,
    ) -> Mapping[str, Any]:
        combined = dict(saved_settings)
        saved_api = saved_settings.get("api_settings", {})
        merged_api = dict(saved_api) if isinstance(saved_api, Mapping) else saved_api
        staged_api = (
            staged_settings.get("api_settings", {})
            if isinstance(staged_settings, Mapping)
            else {}
        )
        if isinstance(merged_api, dict) and isinstance(staged_api, Mapping):
            for key, value in staged_api.items():
                if (
                    key == provider_key
                    and isinstance(value, Mapping)
                    and isinstance(merged_api.get(key), Mapping)
                ):
                    merged_api[key] = {**merged_api[key], **value}
                else:
                    merged_api[key] = value
        combined["api_settings"] = merged_api
        return combined

    def _resolve_hosted_provider(
        self,
        *,
        provider_key: str,
        saved_settings: Mapping[str, Any],
        staged_settings: Mapping[str, Any] | None,
    ) -> tuple[str, str]:
        config = self._combined_hosted_settings(
            saved_settings, staged_settings, provider_key
        )
        if provider_key in ("moonshot", "zai"):
            # The gateway pins a send to the first configured endpoint alias
            # (effective_provider_endpoint); these resolvers read only
            # api_base_url, so pass the alias to list where a send goes.
            try:
                pinned = self._endpoint_from_provider_settings(
                    self._provider_settings_for_key(config, provider_key)
                )
            except ProviderSettingsError:
                pinned = None  # the resolver reports the ambiguous table
            resolver = (
                resolve_moonshot_request
                if provider_key == "moonshot"
                else resolve_zai_request
            )
            resolution = resolver(
                explicit_base_url=pinned,
                app_config=config,
                environ=self.environ,
            )
        else:
            # Engine-driven presets (databricks, ADR-179): resolve through
            # the same public engine seam the chat path dispatches through,
            # so discovery's base URL (incl. the /openai/v1 suffix append)
            # and credential match a real send exactly. The first configured
            # base-URL alias is passed as the explicit base (Qodo finding 2)
            # so a URL spelled ``base_url``/``api_base``/``api_url``/
            # ``endpoint`` discovers against the same endpoint readiness
            # accepted and the send path pins.
            # Deferred: this service is resident at UI-ready via app.py,
            # and the engine must stay off that path (ADR-097 ratchet).
            from tldw_chatbook.LLM_Calls.hosted_provider_engine import (
                resolve_hosted_engine_request,
            )

            resolution = resolve_hosted_engine_request(
                RECORDS_BY_KEY[provider_key],
                explicit_base_url=self._explicit_endpoint_for_engine(
                    provider_key, config
                ),
                app_config=config,
                environ=self.environ,
            )
        return resolution.base_url, resolution.api_key

    def _explicit_endpoint_for_engine(
        self,
        provider_key: str,
        config: Mapping[str, Any],
    ) -> str | None:
        """Return the settings table's alias-resolved URL, if any.

        Args:
            provider_key: Engine preset key being discovered.
            config: Combined saved/staged configuration mapping.

        Returns:
            The first configured base-URL alias from the provider's
            settings table, or ``None`` when none is configured.
        """
        try:
            provider_settings = self._provider_settings_for_key(config, provider_key)
        except ProviderSettingsError:
            return None
        return configured_workspace_base_url(provider_settings)

    def _resolve_endpoint(
        self,
        *,
        provider_key: str,
        saved_settings: Mapping[str, Any],
        staged_settings: Mapping[str, Any] | None,
    ) -> str | None:
        try:
            staged_provider_settings = self._provider_settings_for_key(
                staged_settings, provider_key
            )
            saved_provider_settings = self._provider_settings_for_key(
                saved_settings, provider_key
            )
        except ProviderSettingsError:
            return None
        staged_endpoint = self._endpoint_from_provider_settings(
            staged_provider_settings
        )
        if staged_endpoint:
            return staged_endpoint
        if provider_key in ADAPTER_ONLY_ENDPOINT_KEYS:
            # TASK-41145 review r15ep-rev2: MLX-LM sends to its host and port,
            # never its (ignored) api_url, so it lists there too.
            return mlx_endpoint(saved_provider_settings)
        return effective_provider_endpoint(
            provider_key,
            staged_endpoint,
            saved_provider_settings,
        )

    def _api_key_from_provider_settings(
        self,
        provider_key: str,
        provider_settings: Mapping[str, Any],
    ) -> str | None:
        credential, _source, _env_var = resolve_provider_credential(
            provider_key,
            provider_settings,
            environ=self.environ,
        )
        return credential

    def _resolve_api_key(
        self,
        *,
        provider: str,
        provider_key: str,
        saved_settings: Mapping[str, Any],
        staged_settings: Mapping[str, Any] | None,
    ) -> str | None:
        try:
            staged_provider_settings = self._provider_settings_for_key(
                staged_settings, provider_key
            )
            saved_provider_settings = self._provider_settings_for_key(
                saved_settings, provider_key
            )
        except ProviderSettingsError:
            return None
        staged_source = configured_provider_credential_source(staged_provider_settings)
        if staged_source == "stored":
            pinned_saved_settings = dict(saved_provider_settings)
            pinned_saved_settings["credential_source"] = "stored"
            return self._api_key_from_provider_settings(
                provider_key, pinned_saved_settings
            )
        staged_key = self._api_key_from_provider_settings(
            provider_key, staged_provider_settings
        )
        if (
            "api_key" in staged_provider_settings
            or ("api_key_env_var" in staged_provider_settings)
            or "credential_source" in staged_provider_settings
        ):
            return staged_key
        saved_key = self._api_key_from_provider_settings(
            provider_key, saved_provider_settings
        )
        if saved_key:
            return saved_key

        readiness = get_provider_readiness(
            provider, saved_settings, environ=self.environ
        )
        return readiness.api_key

    def _current_endpoint_fingerprint(
        self,
        *,
        provider_key: str,
        staged_settings: Mapping[str, Any] | None = None,
    ) -> str | None:
        saved_settings = self._settings()
        if provider_key in _STRICT_HOSTED_PROVIDER_KEYS:
            try:
                endpoint, _api_key = self._resolve_hosted_provider(
                    provider_key=provider_key,
                    saved_settings=saved_settings,
                    staged_settings=staged_settings,
                )
            except ChatConfigurationError:
                return None
        else:
            endpoint = self._resolve_endpoint(
                provider_key=provider_key,
                saved_settings=saved_settings,
                staged_settings=staged_settings,
            )
        return fingerprint_endpoint(endpoint) if endpoint else None

    def get_health(self) -> dict[str, Any]:
        self._enforce("llm.catalog.health.observe.local")
        catalog = self._catalog()
        return {
            "status": "catalog_available",
            "service": "local_llm_catalog",
            "total_providers": len(catalog),
            "total_models": sum(len(models) for models in catalog.values()),
        }

    def list_providers(self, *, include_deprecated: bool = False) -> dict[str, Any]:
        del include_deprecated
        self._enforce("llm.catalog.providers.list.local")
        catalog = self._catalog()
        providers = [
            self._provider_record(provider, models)
            for provider, models in catalog.items()
        ]
        return {
            "providers": providers,
            "default_provider": self.default_provider
            or (providers[0]["name"] if providers else None),
            "total_configured": len(providers),
        }

    def get_provider(
        self, provider_name: str, *, include_deprecated: bool = False
    ) -> dict[str, Any]:
        del include_deprecated
        self._enforce("llm.catalog.providers.detail.local")
        catalog = self._catalog()
        if provider_name not in catalog:
            raise ValueError(f"Unknown local LLM provider: {provider_name}")
        return self._provider_record(provider_name, catalog[provider_name])

    def list_model_metadata(
        self,
        *,
        include_deprecated: bool = False,
        refresh_openrouter: bool = False,
        model_type: str | list[str] | None = None,
        input_modality: str | list[str] | None = None,
        output_modality: str | list[str] | None = None,
    ) -> dict[str, Any]:
        del include_deprecated, refresh_openrouter, input_modality, output_modality
        self._enforce("llm.catalog.models.list.local")
        records = [
            self._model_record(provider, model)
            for provider, models in self._catalog().items()
            for model in models
            if self._matches_filter("chat", model_type)
        ]
        return {"models": records, "total": len(records)}

    def list_models(
        self,
        *,
        include_deprecated: bool = False,
        model_type: str | list[str] | None = None,
        input_modality: str | list[str] | None = None,
        output_modality: str | list[str] | None = None,
    ) -> list[str]:
        del include_deprecated, input_modality, output_modality
        self._enforce("llm.catalog.models.list.local")
        if not self._matches_filter("chat", model_type):
            return []
        return [
            f"{provider}/{model}"
            for provider, models in self._catalog().items()
            for model in models
        ]

    def get_model_metadata(
        self,
        model_id: str,
        *,
        include_deprecated: bool = False,
        refresh_openrouter: bool = False,
        model_type: str | list[str] | None = None,
        input_modality: str | list[str] | None = None,
        output_modality: str | list[str] | None = None,
    ) -> dict[str, Any]:
        del include_deprecated, refresh_openrouter, input_modality, output_modality
        self._enforce("llm.catalog.models.detail.local")
        if not self._matches_filter("chat", model_type):
            raise ValueError(f"Unknown local LLM model: {model_id}")
        for provider, models in self._catalog().items():
            for model in models:
                record = self._model_record(provider, model)
                if model_id in {record["id"], model}:
                    return record
        raise ValueError(f"Unknown local LLM model: {model_id}")

    @_provider_recovery.catalog_call
    async def discover_models(
        self,
        *,
        provider: str,
        staged_settings: Mapping[str, Any] | None = None,
        use_shared_cache: bool = True,
    ) -> ModelDiscoveryResult:
        """Discover OpenAI-compatible models from a configured provider endpoint."""
        self._enforce("llm.catalog.models.discover.local")
        recovered = _provider_recovery.recovered_settings()
        catalog = (
            recovered.get("providers", {}) if recovered is not None else self._catalog()
        )
        provider_resolution = resolve_provider_list_key(provider, catalog)
        if provider_resolution.status == "missing":
            return ModelDiscoveryResult(
                provider=provider,
                provider_list_key=None,
                endpoint_fingerprint=None,
                status="error",
                error=ModelDiscoveryError(
                    kind="missing_endpoint",
                    message="No matching provider model list exists in [providers].",
                    recovery_hint="Add the provider to [providers] before discovering models.",
                ),
            )
        if provider_resolution.status == "ambiguous":
            return ModelDiscoveryResult(
                provider=provider,
                provider_list_key=None,
                endpoint_fingerprint=None,
                status="error",
                error=ModelDiscoveryError(
                    kind="ambiguous_provider_key",
                    message="Multiple provider model lists match this provider.",
                    recovery_hint="Rename or remove duplicate provider model-list keys first.",
                ),
            )

        saved_settings = recovered if recovered is not None else self._settings()
        provider_key = provider_resolution.normalized_provider
        if self._has_ambiguous_provider_settings(
            staged_settings,
            provider_key,
        ) or self._has_ambiguous_provider_settings(saved_settings, provider_key):
            return ModelDiscoveryResult(
                provider=provider,
                provider_list_key=provider_resolution.provider_list_key,
                endpoint_fingerprint=None,
                status="error",
                error=ModelDiscoveryError(
                    kind="ambiguous_provider_key",
                    message="Multiple provider setting blocks match this provider.",
                    recovery_hint="Keep only one normalized api_settings block for this provider before discovering models.",
                ),
            )

        api_key: str | None = None
        if provider_key == "tldw_server":
            from tldw_chatbook.LLM_Calls.tldw_server_gateway import (
                discover_gateway_models,
                resolve_tldw_server_gateway_connection,
            )
            from tldw_chatbook.LLM_Provider_Catalog.server_llm_provider_catalog_service import (
                ServerLLMProviderCatalogService,
            )
            from tldw_chatbook.runtime_policy.bootstrap import (
                build_runtime_api_client,
            )

            client = None
            try:
                conn = resolve_tldw_server_gateway_connection(app_config=saved_settings)
                client = build_runtime_api_client(
                    app_config=saved_settings,
                    endpoint_url=conn.base_url,
                    auth_token=conn.secret,
                    auth_method=conn.auth_mode,
                )
                server_catalog = ServerLLMProviderCatalogService(client)
                gateway_entries = await discover_gateway_models(server_catalog)
                discovered_ids = tuple(entry.qualified_id for entry in gateway_entries)
                return ModelDiscoveryResult(
                    provider=provider,
                    provider_list_key=provider_resolution.provider_list_key or provider,
                    endpoint_fingerprint=fingerprint_endpoint(conn.base_url),
                    status="ok",
                    models=discovered_ids,
                )
            except Exception as exc:
                return ModelDiscoveryResult(
                    provider=provider,
                    provider_list_key=provider_resolution.provider_list_key or provider,
                    endpoint_fingerprint=None,
                    status="error",
                    error=ModelDiscoveryError(
                        kind="discovery_failed",
                        message=f"tldw_server gateway model discovery failed: {exc}",
                        recovery_hint="Verify [tldw_api] connection and credentials.",
                    ),
                )
            finally:
                if client is not None:
                    close_fn = getattr(client, "close", None)
                    if callable(close_fn):
                        try:
                            await close_fn()
                        except Exception:
                            pass

        if provider_key in _STRICT_HOSTED_PROVIDER_KEYS:
            try:
                endpoint, api_key = self._resolve_hosted_provider(
                    provider_key=provider_key,
                    saved_settings=saved_settings,
                    staged_settings=staged_settings,
                )
            except ChatConfigurationError:
                return ModelDiscoveryResult(
                    provider=provider,
                    provider_list_key=provider_resolution.provider_list_key,
                    endpoint_fingerprint=None,
                    status="error",
                    error=ModelDiscoveryError(
                        kind="invalid_provider_settings",
                        message="Provider settings are invalid for model discovery.",
                        recovery_hint=(
                            f"Repair api_settings.{provider_key} before discovering models."
                        ),
                    ),
                )
        else:
            endpoint = self._resolve_endpoint(
                provider_key=provider_key,
                saved_settings=saved_settings,
                staged_settings=staged_settings,
            )
        if endpoint is None:
            return ModelDiscoveryResult(
                provider=provider,
                provider_list_key=provider_resolution.provider_list_key,
                endpoint_fingerprint=None,
                status="error",
                error=ModelDiscoveryError(
                    kind="missing_endpoint",
                    message="No model discovery endpoint is configured for this provider.",
                    recovery_hint="Add api_base_url, base_url, api_url, or endpoint under the provider settings.",
                ),
            )
        models_url = build_models_url(endpoint, provider_key)
        if not supports_openai_compatible_model_discovery(
            provider_key, endpoint
        ) or not validate_url(models_url):
            # TASK-36380: koboldcpp names the endpoint contract's reason and
            # points at the native /api/v1/generate route its sends need;
            # TASK-38963 review: every provider names the contract's reason.
            reason = contract_refusal_reason(provider_key, endpoint)
            hint = KOBOLDCPP_ENDPOINT_HINT if provider_key == "koboldcpp" else ""
            return ModelDiscoveryResult(
                provider=provider,
                provider_list_key=provider_resolution.provider_list_key,
                endpoint_fingerprint=fingerprint_endpoint(endpoint),
                status="unsupported",
                error=ModelDiscoveryError(
                    kind="unsupported_endpoint",
                    message=reason
                    or "This endpoint is not a valid OpenAI-compatible models endpoint.",
                    recovery_hint=hint
                    if reason
                    else "Configure an explicit http:// or https:// /v1 models endpoint before discovering models.",
                ),
            )

        if api_key is None:
            api_key = self._resolve_api_key(
                provider=provider,
                provider_key=provider_key,
                saved_settings=saved_settings,
                staged_settings=staged_settings,
            )
        provider_list_key = provider_resolution.provider_list_key or provider
        result = await self.discovery_client(
            provider=provider,
            provider_list_key=provider_list_key,
            endpoint=endpoint,
            api_key=api_key,
        )
        _record_key_check_verdict(provider_key, api_key, result)
        if use_shared_cache and result.status == "success":
            self.discovery_cache.replace(
                provider_list_key,
                result.endpoint_fingerprint or fingerprint_endpoint(endpoint),
                result.models,
            )
        return result

    def startup_refresh_scope(
        self,
        *,
        catalog_settings: ModelCatalogSettings,
        provider_list_keys: Sequence[str] = AUTO_REFRESH_PROVIDER_LIST_KEYS,
    ) -> StartupRefreshScope:
        """What ``refresh_stale_configured_providers(force=True)`` would fetch.

        TASK-34100.10 AC#7: the "Check model lists online?" question names
        these, so it never lists a provider with no key. The gates are the
        refresh loop's own, in its order (a parity test pins the two); the
        loop is not routed through this so its outcomes stay byte-identical.

        Args:
            catalog_settings: Parsed ``[model_catalog]`` settings.
            provider_list_keys: Provider list keys to consider.

        Returns:
            The keyed and keyless providers, in request order.
        """
        self._enforce("llm.catalog.models.discover.local")
        catalog = self._catalog()
        saved_settings = self._settings()
        keyed: list[str] = []
        public: list[str] = []
        for requested_key in provider_list_keys:
            try:
                resolution = resolve_provider_list_key(requested_key, catalog)
                list_key = resolution.provider_list_key
                if resolution.status != "resolved" or list_key is None:
                    continue
                provider_key = resolution.normalized_provider
                if provider_key in catalog_settings.auto_refresh_disabled:
                    continue
                api_key = self._resolve_api_key(
                    provider=list_key,
                    provider_key=provider_key,
                    saved_settings=saved_settings,
                    staged_settings=None,
                )
                if api_key is None and provider_key != "openrouter":
                    continue
                if self._current_endpoint_fingerprint(provider_key=provider_key) is None:
                    continue
            except Exception:  # noqa: BLE001 - the refresh skips it as failed
                continue
            (keyed if api_key is not None else public).append(list_key)
        return StartupRefreshScope(keyed=tuple(keyed), public=tuple(public))

    @_provider_recovery.unqualified
    async def refresh_stale_configured_providers(
        self,
        *,
        catalog_settings: ModelCatalogSettings,
        disk_store: ModelCatalogDiskStore,
        provider_list_keys: Sequence[str] = AUTO_REFRESH_PROVIDER_LIST_KEYS,
        merge_cap: int = SELECTOR_MERGE_CAP,
        force: bool = False,
        on_config_saved: Callable[[], None] | None = None,
    ) -> RefreshReport:
        """Refresh stale cloud-provider catalogs; optionally append new models to config.

        Never raises for per-provider failures; each becomes a "failed" outcome.
        The per-provider fetches are independent HTTPS GETs, so they fan out
        concurrently via ``asyncio.gather`` and the pass costs the slowest
        provider rather than the sum of all providers; failure isolation stays
        per provider and outcomes are reported in ``provider_list_keys`` order.
        Write-through is append-only, computed against the pre-fetch cache entry,
        with a baseline guard for oversized first fetches (ADR-020).

        Args:
            catalog_settings: Parsed ``[model_catalog]`` settings (enable flag,
                staleness threshold, opt-out and write-to-config provider sets).
            disk_store: Disk-backed catalog store; consulted for staleness,
                updated with fetched IDs, pruned to configured providers, and
                saved in a finally block.
            provider_list_keys: Provider list keys to consider for refresh.
            merge_cap: Maximum catalog size written to config on a first fetch.
            force: Refetch even when the disk entry is still fresh.
            on_config_saved: Optional callback invoked after models are
                appended to the saved config.

        Returns:
            RefreshReport: One outcome per requested provider key, in the
            order the keys were requested.
        """
        self._enforce("llm.catalog.models.discover.local")
        disk_write_failed = False
        catalog = self._catalog()
        saved_settings = self._settings()
        # Outcome slots are indexed by requested position so the concurrent
        # fetch phase cannot reorder the report: setup decisions fill their
        # slot immediately, fetched providers fill theirs once their result
        # is processed below.
        outcomes: list[ProviderRefreshOutcome | None] = [None] * len(
            provider_list_keys
        )
        # Providers that passed setup and owe one fetch, in request order:
        # (slot index, list key, normalized provider key, endpoint
        # fingerprint, pre-fetch diff base, configured model IDs).
        pending: list[tuple[int, str, str, str, set[str], set[str]]] = []

        try:
            for index, requested_key in enumerate(provider_list_keys):
                # Everything per-provider (resolve/api-key/fingerprint/previous-ids
                # setup) lives inside the try: one provider blowing up must not
                # abort the remaining refreshes.
                list_key: str | None = None
                try:
                    resolution = resolve_provider_list_key(requested_key, catalog)
                    if (
                        resolution.status != "resolved"
                        or resolution.provider_list_key is None
                    ):
                        outcomes[index] = ProviderRefreshOutcome(
                            provider_list_key=requested_key,
                            status="skipped_not_ready",
                        )
                        continue
                    provider_key = resolution.normalized_provider
                    list_key = resolution.provider_list_key

                    if provider_key in catalog_settings.auto_refresh_disabled:
                        outcomes[index] = ProviderRefreshOutcome(
                            provider_list_key=list_key, status="skipped_disabled"
                        )
                        continue

                    api_key = self._resolve_api_key(
                        provider=list_key,
                        provider_key=provider_key,
                        saved_settings=saved_settings,
                        staged_settings=None,
                    )
                    # OpenRouter's catalog is public; everything else needs credentials.
                    if api_key is None and provider_key != "openrouter":
                        outcomes[index] = ProviderRefreshOutcome(
                            provider_list_key=list_key, status="skipped_not_ready"
                        )
                        continue

                    fingerprint = self._current_endpoint_fingerprint(
                        provider_key=provider_key
                    )
                    if fingerprint is None:
                        outcomes[index] = ProviderRefreshOutcome(
                            provider_list_key=list_key, status="skipped_not_ready"
                        )
                        continue

                    if not force and not disk_store.is_stale(
                        list_key,
                        fingerprint,
                        stale_after_hours=catalog_settings.stale_after_hours,
                    ):
                        outcomes[index] = ProviderRefreshOutcome(
                            provider_list_key=list_key, status="skipped_fresh"
                        )
                        continue

                    # Snapshot the pre-fetch cache entry for the diff BEFORE the
                    # concurrent discover_models calls replace it (also empty
                    # after fingerprint change/corruption — the baseline guard
                    # below keeps that safe). All snapshots are taken up front,
                    # before any fetch runs.
                    previous_ids = {
                        model.model_id
                        for model in self.discovery_cache.list(list_key, fingerprint)
                    }
                    saved_ids = set(catalog.get(list_key, []))
                    pending.append(
                        (
                            index,
                            list_key,
                            provider_key,
                            fingerprint,
                            previous_ids,
                            saved_ids,
                        )
                    )
                except Exception as exc:
                    # No traceback: the log file sink runs with diagnose=True, which
                    # would dump frame locals (api_key, headers) into the log file.
                    logger.warning(
                        f"Model catalog refresh failed for {list_key or requested_key}: "
                        f"{type(exc).__name__}"
                    )
                    outcomes[index] = ProviderRefreshOutcome(
                        provider_list_key=list_key or requested_key,
                        status="failed",
                        error_kind="unexpected",
                    )

            # Fan the independent fetches out concurrently and keep
            # ``return_exceptions=True`` so one provider's blown-up request
            # neither aborts the others nor this pass; the exception objects
            # become "failed" outcomes below, preserving the sequential
            # behavior of a discover_models() raise.
            results = await asyncio.gather(
                *(
                    self.discover_models(provider=list_key)
                    for _i, list_key, _key, _fp, _prev, _saved in pending
                ),
                return_exceptions=True,
            )

            for (
                index,
                list_key,
                provider_key,
                fingerprint,
                previous_ids,
                saved_ids,
            ), result in zip(pending, results, strict=True):
                # The whole post-fetch step (diff/write-through/disk record)
                # stays inside its own try: one provider blowing up must not
                # abort the remaining refreshes, exactly as when this loop was
                # fused with the setup loop above.
                try:
                    if isinstance(result, BaseException):
                        raise result
                    if result.status != "success":
                        if result.error and result.error.kind == "missing_credentials":
                            # Bad/rejected key: quiet not-ready skip, no per-launch nagging.
                            logger.debug(
                                f"Model catalog auto-refresh skipped for {list_key}: "
                                "credentials were rejected"
                            )
                            outcomes[index] = ProviderRefreshOutcome(
                                provider_list_key=list_key,
                                status="skipped_not_ready",
                            )
                            continue
                        error_kind = (
                            result.error.kind if result.error else "request_failed"
                        )
                        # TASK-38963 review r10e-rev3: no endpoint in the log;
                        # one holding a pasted key went past the file redaction.
                        logger.info(
                            f"Model catalog auto-refresh failed for {list_key}: "
                            f"{error_kind}"
                        )
                        outcomes[index] = ProviderRefreshOutcome(
                            provider_list_key=list_key,
                            status="failed",
                            error_kind=error_kind,
                        )
                        continue

                    fresh_ids = [model.model_id for model in result.models]
                    new_ids = tuple(
                        model_id
                        for model_id in fresh_ids
                        if model_id not in previous_ids and model_id not in saved_ids
                    )

                    saved_to_config: tuple[str, ...] = ()
                    write_failed = False
                    status = "refreshed"
                    if provider_key in catalog_settings.write_to_config:
                        if not previous_ids and len(fresh_ids) > merge_cap:
                            # Oversized first fetch: establish baseline, append nothing so
                            # e.g. OpenRouter's 300+ catalog is never dumped into config.
                            status = "baseline"
                        elif new_ids:
                            self._enforce("llm.catalog.models.persist.local")
                            # Re-read current settings so the append base is the latest file
                            # state, not the startup snapshot.
                            fresh_providers = self._providers_from_settings(
                                self._settings()
                            )
                            persist_result = persist_discovered_models_to_settings(
                                providers_config=fresh_providers,
                                requested_provider=list_key,
                                model_ids=new_ids,
                                save_callback=self.save_discovered_models_callback,
                            )
                            if (
                                persist_result.status == "saved"
                                and persist_result.saved_model_ids
                            ):
                                saved_to_config = persist_result.saved_model_ids
                                if on_config_saved is not None:
                                    on_config_saved()
                            elif persist_result.status == "error":
                                # Cache is already updated; config untouched. Log + surface
                                # in the consolidated notification (spec error handling).
                                write_failed = True
                                logger.warning(
                                    f"Model catalog write-through failed for {list_key}: "
                                    f"{persist_result.message}"
                                )

                    try:
                        disk_store.record(list_key, fingerprint, fresh_ids)
                    except (TypeError, ValueError):
                        disk_write_failed = True
                        logger.warning(
                            f"Model catalog disk cache skipped for {list_key} "
                            "(reason=validation_error)"
                        )
                    outcomes[index] = ProviderRefreshOutcome(
                        provider_list_key=list_key,
                        status=status,
                        new_model_ids=new_ids,
                        saved_model_ids=saved_to_config,
                        write_failed=write_failed,
                    )
                except Exception as exc:
                    # No traceback: the log file sink runs with diagnose=True, which
                    # would dump frame locals (api_key, headers) into the log file.
                    logger.warning(
                        f"Model catalog refresh failed for {list_key}: "
                        f"{type(exc).__name__}"
                    )
                    outcomes[index] = ProviderRefreshOutcome(
                        provider_list_key=list_key,
                        status="failed",
                        error_kind="unexpected",
                    )
        finally:
            # Keep-set is the configured catalog only: entries for providers no
            # longer in [providers] are pruned even when still requested here.
            # One prune + save for the whole pass, after all results — not per
            # provider.
            disk_store.prune(set(catalog))
            try:
                disk_store.save()
            except (OSError, TypeError, ValueError) as exc:
                # Persistence hiccup: in-memory cache is updated for this session;
                # don't discard the whole report over it.
                disk_write_failed = True
                logger.warning(
                    "Could not persist model catalog cache "
                    f"(reason={type(exc).__name__})"
                )
        return RefreshReport(
            outcomes=tuple(
                outcome
                if outcome is not None
                else ProviderRefreshOutcome(
                    provider_list_key=requested_key,
                    status="failed",
                    error_kind="unexpected",
                )
                for requested_key, outcome in zip(provider_list_keys, outcomes)
            ),
            disk_write_failed=disk_write_failed,
        )
    def list_discovered_models(
        self,
        *,
        provider: str | None = None,
        staged_settings: Mapping[str, Any] | None = None,
    ) -> tuple[DiscoveredModel, ...]:
        """Return runtime-discovered models, optionally scoped to one provider."""
        self._enforce("llm.catalog.models.list.local")
        if provider is None:
            return self.discovery_cache.list()
        provider_resolution = resolve_provider_list_key(provider, self._catalog())
        if (
            provider_resolution.status != "resolved"
            or provider_resolution.provider_list_key is None
        ):
            return ()
        current_endpoint = self._current_endpoint_fingerprint(
            provider_key=provider_resolution.normalized_provider,
            staged_settings=staged_settings,
        )
        return self.discovery_cache.list(
            provider_resolution.provider_list_key, current_endpoint
        )

    def has_discovered_model_snapshot(
        self,
        *,
        provider: str,
        staged_settings: Mapping[str, Any] | None = None,
    ) -> bool:
        """Return whether the current provider endpoint has a cached snapshot."""
        self._enforce("llm.catalog.models.list.local")
        provider_resolution = resolve_provider_list_key(provider, self._catalog())
        if (
            provider_resolution.status != "resolved"
            or provider_resolution.provider_list_key is None
        ):
            return False
        current_endpoint = self._current_endpoint_fingerprint(
            provider_key=provider_resolution.normalized_provider,
            staged_settings=staged_settings,
        )
        if current_endpoint is None:
            return False
        return self.discovery_cache.has_snapshot(
            provider_resolution.provider_list_key,
            current_endpoint,
        )

    def clear_discovered_models(self, *, provider: str | None = None) -> None:
        """Clear runtime-discovered models globally or for one provider."""
        self._enforce("llm.catalog.models.persist.local")
        if provider is None:
            self.discovery_cache.clear()
            return
        provider_resolution = resolve_provider_list_key(provider, self._catalog())
        if (
            provider_resolution.status == "resolved"
            and provider_resolution.provider_list_key is not None
        ):
            self.discovery_cache.clear(provider_resolution.provider_list_key)

    def merge_saved_and_discovered_models(
        self,
        *,
        provider: str,
        staged_settings: Mapping[str, Any] | None = None,
    ) -> tuple[MergedModelEntry, ...]:
        """Return saved models followed by uncached runtime-discovered additions."""
        self._enforce("llm.catalog.models.list.local")
        catalog = self._catalog()
        provider_resolution = resolve_provider_list_key(provider, catalog)
        if (
            provider_resolution.status != "resolved"
            or provider_resolution.provider_list_key is None
        ):
            raise ValueError(f"Unknown or ambiguous local LLM provider: {provider}")
        provider_list_key = provider_resolution.provider_list_key
        current_endpoint = self._current_endpoint_fingerprint(
            provider_key=provider_resolution.normalized_provider,
            staged_settings=staged_settings,
        )
        return merge_saved_and_discovered_models(
            saved_model_ids=catalog.get(provider_list_key, []),
            discovered_models=self.discovery_cache.list(
                provider_list_key, current_endpoint
            ),
            provider=provider_list_key,
            provider_list_key=provider_list_key,
            capability_resolver=self.capability_resolver,
        )

    def persist_discovered_models_to_settings(
        self,
        *,
        provider: str,
        model_ids: Sequence[object],
    ) -> PersistenceResult:
        """Explicitly append selected discovered model IDs to the provider model list."""
        self._enforce("llm.catalog.models.persist.local")
        return persist_discovered_models_to_settings(
            providers_config=self._catalog(),
            requested_provider=provider,
            model_ids=model_ids,
            save_callback=self.save_discovered_models_callback,
        )

    @staticmethod
    def _providers_from_settings(settings: Mapping[str, Any]) -> dict[str, list[str]]:
        providers = (
            settings.get("providers", {}) if isinstance(settings, Mapping) else {}
        )
        if not isinstance(providers, Mapping):
            return {}
        return {
            str(provider): [str(m) for m in models if isinstance(m, str)]
            for provider, models in providers.items()
            if isinstance(provider, str) and isinstance(models, list)
        }
