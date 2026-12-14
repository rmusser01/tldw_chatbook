"""Explicit exchange through the private server definition routes in ADR-138."""

from __future__ import annotations

import asyncio
import json
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tldw_chatbook.Provider_Contract.provider_endpoint_contract import (
    safe_endpoint_display,
)
from tldw_chatbook.Utils.input_validation import validate_bounded_integer
from tldw_chatbook.runtime_policy.server_context import ServerContextError
from tldw_chatbook.runtime_policy.types import PolicyDeniedError
from tldw_chatbook.tldw_api.exceptions import APIResponseError, TLDWAPIError
from tldw_chatbook.Workflows.document_service import DocumentService, _decode, _encode
from tldw_chatbook.Workflows.models import InvalidDraft

if TYPE_CHECKING:
    from tldw_chatbook.runtime_policy.enforcement import ServicePolicyEnforcer
    from tldw_chatbook.runtime_policy.server_context import RuntimeServerContextProvider


_DEFINITION_LIMIT = 256 * 1024
_REQUEST_SECONDS = 20
_COLLISION = "Workflow with same name and version already exists"
_UNCERTAIN = "The server may have created the definition. Check Fetch from server before trying again."
_SCOPE_CHANGED = "The server connection or account changed. Reopen the exchange."


class ExchangeError(ValueError):
    """A content-free failure safe for the Workflows status line."""


# Definition and step envelopes pinned to tldw_server dev eac8632468.
# Forbid extras and coercion here because the server may discard or change them.
class _ServerStep(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    id: str
    type: str
    name: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)
    retry: int | None = 0
    timeout_seconds: float | None = 300
    on_success: str | None = None
    on_failure: str | None = None
    on_timeout: str | None = None


class _ServerDefinition(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    name: str
    version: int = Field(default=1, ge=1, le=2**63 - 1)
    description: str | None = None
    tags: list[str] = Field(default_factory=list)
    inputs: dict[str, Any] = Field(default_factory=dict)
    on_completion_webhook: dict[str, Any] | str | None = None
    steps: list[_ServerStep] = Field(max_length=50)
    metadata: dict[str, Any] = Field(default_factory=dict)
    visibility: Literal["private"] = "private"


def _exact(raw: str) -> Any:
    return json.loads(raw, parse_float=Decimal, parse_int=Decimal)


def _same_json(left: Any, right: Any) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _same_json(value, right[key]) for key, value in left.items()
        )
    if isinstance(left, list):
        return len(left) == len(right) and all(
            _same_json(a, b) for a, b in zip(left, right, strict=True)
        )
    if isinstance(left, Decimal) and left.is_zero() and right.is_zero():
        return left.is_signed() == right.is_signed()
    return left == right


def _contains_inline_credentials(value: Any) -> bool:
    if isinstance(value, dict):
        signing = value.get("signing")
        return (
            "api_key" in value
            or (isinstance(signing, dict) and "secret" in signing)
            or any(_contains_inline_credentials(item) for item in value.values())
        )
    if isinstance(value, list):
        return any(_contains_inline_credentials(item) for item in value)
    return False


def prepare_publication(raw: str) -> str:
    """Return the exact JSON to review and send, including server defaults.

    Raises:
        ExchangeError: The server schema or numeric encoding would change a
            provided field, or the publication exceeds the server's limit.
    """
    try:
        # Local decoding bounds nesting and rejects duplicate keys before use.
        document = _decode(raw)
        if _contains_inline_credentials(document):
            raise ExchangeError(
                "Remove inline API keys and signing secrets before publishing. Use runtime secret references."
            )
        model = _ServerDefinition.model_validate(json.loads(raw))
        provided = json.dumps(model.model_dump(exclude_unset=True), allow_nan=False)
        if not _same_json(_exact(raw), _exact(provided)):
            raise ExchangeError(
                "Server publication would change a JSON value. Review the saved definition."
            )
        payload = model.model_dump()
        if (
            len(json.dumps(payload, separators=(",", ":"), allow_nan=False))
            > _DEFINITION_LIMIT
        ):
            raise ExchangeError("The definition exceeds the server's 256 KiB limit.")
        return json.dumps(payload, indent=2, allow_nan=False)
    except ValidationError as error:
        issue = error.errors(
            include_input=False, include_context=False, include_url=False
        )[0]
        path = ".".join(str(part)[:60] for part in issue["loc"])
        field = json.dumps(path[:120])
        problem = (
            "would be discarded"
            if issue["type"] == "extra_forbidden"
            else "has an unsupported value"
        )
        raise ExchangeError(
            f"Server field {field} {problem}. Review Advanced JSON."
        ) from None
    except ExchangeError:
        raise
    except (ValueError, InvalidOperation, OverflowError, RecursionError):
        raise ExchangeError(
            "The saved definition cannot be represented by the server's JSON schema."
        ) from None


def _server_id(value: Any) -> int:
    if type(value) is not int:
        raise ExchangeError("The server returned an invalid workflow ID.")
    try:
        return validate_bounded_integer(value, minimum=1, maximum=2**63 - 1)
    except ValueError:
        raise ExchangeError("The server returned an invalid workflow ID.") from None


class WorkflowExchange:
    """A short-lived exchange bound to the selected server and account."""

    def __init__(
        self, provider: RuntimeServerContextProvider, policy: ServicePolicyEnforcer
    ):
        self._provider = provider
        self._policy = policy
        self._state = provider.runtime_context.snapshot()
        context = provider.get_active_context()
        self._target = (context.active_server_id, context.base_url)
        self._client = provider.build_client()
        self._expected_user: str | None = None
        self.destination = safe_endpoint_display(context.base_url)

    @classmethod
    async def connect(
        cls,
        provider: RuntimeServerContextProvider,
        policy: ServicePolicyEnforcer,
        action: Literal["list", "create"],
    ) -> WorkflowExchange:
        """Resolve the active client and verify the account for this exchange."""
        try:
            policy.require_allowed(action_id=f"workflows.definition.{action}.server")
            exchange = cls(provider, policy)
            identity = await exchange._request(action)
            user = identity.get("user_id") if isinstance(identity, dict) else None
            if (
                not isinstance(user, str)
                or not user.isascii()
                or not user.isdecimal()
                or len(user) > 64
            ):
                raise ExchangeError(
                    "The server did not identify the authenticated workflow account."
                )
            exchange._expected_user = user
            account = identity.get("username")
            exchange.destination += (
                f" · {json.dumps(account[:80])} (account {user})"
                if isinstance(account, str) and account
                else f" · account {user}"
            )
            return exchange
        except PolicyDeniedError:
            raise ExchangeError(
                "Workflow exchange requires an available authenticated server in Server mode."
            ) from None
        except (ServerContextError, TLDWAPIError, TimeoutError):
            raise ExchangeError(
                "Could not verify access to the active server's Workflows API."
            ) from None

    def _require_current(self, action: str) -> None:
        try:
            self._policy.require_allowed(
                action_id=f"workflows.definition.{action}.server"
            )
            context = self._provider.get_active_context()
            if (
                self._state == self._provider.runtime_context.snapshot()
                and self._target == (context.active_server_id, context.base_url)
                and self._client is self._provider.build_client()
            ):
                return
        except (PolicyDeniedError, ServerContextError):
            pass
        raise ExchangeError(_SCOPE_CHANGED)

    async def _request(self, action: str, **kwargs: Any) -> Any:
        from tldw_chatbook.tldw_api.workflows_exchange import (
            workflow_definition_response,
        )

        self._require_current(action)
        async with asyncio.timeout(_REQUEST_SECONDS):
            body = await workflow_definition_response(
                self._client, expected_user=self._expected_user, **kwargs
            )
        try:
            return await asyncio.to_thread(lambda: _decode(body.decode("utf-8")))
        except (UnicodeError, ValueError):
            raise ExchangeError("The server returned invalid workflow JSON.") from None

    async def choices(self) -> tuple[tuple[str, str], ...]:
        """Read available definition summaries for the server picker."""
        try:
            rows = await self._request("list")
        except (TLDWAPIError, TimeoutError):
            raise ExchangeError(
                "Could not list workflows on the active server."
            ) from None
        if not isinstance(rows, list):
            raise ExchangeError("The server returned an invalid workflow list.")
        choices = {}
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("name"), str):
                raise ExchangeError("The server returned an invalid workflow summary.")
            identifier = str(_server_id(row.get("id")))
            version = row.get("version")
            if type(version) is not int or identifier in choices:
                raise ExchangeError("The server returned an invalid workflow summary.")
            choices[identifier] = (
                f"{json.dumps(row['name'][:100])} · v{version} · #{identifier}"
            )
        return tuple((label, identifier) for identifier, label in choices.items())

    async def fetch(self, definition_id: int) -> str:
        """Return stored JSON with its opaque fields and numbers intact."""
        try:
            result = await self._request(
                "detail", definition_id=_server_id(definition_id)
            )
        except (TLDWAPIError, TimeoutError):
            raise ExchangeError(
                "Could not read that workflow. Check server access and refresh the list."
            ) from None
        if (
            not isinstance(result, dict)
            or type(result.get("id")) is not int
            or result["id"] != definition_id
            or not isinstance(result.get("definition"), dict)
        ):
            raise ExchangeError(
                "The server returned a different or invalid workflow definition."
            )
        raw = _encode(result["definition"])
        try:
            await asyncio.to_thread(DocumentService.project, raw)
        except InvalidDraft:
            raise ExchangeError(
                "The server definition cannot be imported into Workflows."
            ) from None
        self._require_current("detail")
        return raw

    async def publish(self, reviewed_json: str) -> int:
        """Create once and verify the stored definition by its returned ID."""
        self._require_current("create")
        try:
            response = await self._request("create", publication=reviewed_json)
        except APIResponseError as error:
            if error.status_code == 412:
                raise ExchangeError(_SCOPE_CHANGED) from None
            if (
                error.status_code == 422
                and error.response_data.get("detail") == _COLLISION
            ):
                raise ExchangeError(
                    "That name and version already exist on the server. Save a different version or name before publishing."
                ) from None
            if 400 <= error.status_code < 500:
                raise ExchangeError(
                    f"The server refused publication (HTTP {error.status_code})."
                ) from None
            raise ExchangeError(_UNCERTAIN) from None
        except (TLDWAPIError, TimeoutError, ExchangeError):
            raise ExchangeError(_UNCERTAIN) from None
        try:
            definition_id = _server_id(
                response.get("id") if isinstance(response, dict) else None
            )
        except ExchangeError:
            raise ExchangeError(_UNCERTAIN) from None
        try:
            stored = await self.fetch(definition_id)
            if _same_json(_exact(reviewed_json), _exact(stored)):
                return definition_id
        except (ExchangeError, ValueError, InvalidOperation, RecursionError):
            pass
        raise ExchangeError(
            f"Server definition #{definition_id} was created. Readback could not verify its contents. Inspect it before trying again."
        )
