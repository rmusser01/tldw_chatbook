"""Credential-free Console provider destination and disclosure state."""

from __future__ import annotations

from dataclasses import dataclass, replace
from ipaddress import IPv4Address, IPv6Address, ip_address, ip_network
from string import hexdigits
from typing import TYPE_CHECKING
from unicodedata import category
from urllib.parse import SplitResult, unquote, urlsplit, urlunsplit

from tldw_chatbook.Chat.console_endpoint_provenance import (
    ConsoleEndpointProvenance,
)
from tldw_chatbook.Chat.console_dispatch_checkpoint import (
    ConsoleEgressClass,
    ConsoleResolvedDestination,
)
from tldw_chatbook.Provider_Contract.provider_endpoint_contract import (
    canonical_endpoint_host,
)

if TYPE_CHECKING:
    from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderResolution


_UNKNOWN_ENDPOINT_IDENTITY = "external/unknown"
_LOCAL_TRANSPORT_SCHEMES = frozenset({"unix", "http+unix"})
_HTTP_SCHEMES = frozenset({"http", "https"})
_PRIVATE_IPV4_NETWORKS = tuple(
    ip_network(cidr) for cidr in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
)
_UNIQUE_LOCAL_IPV6 = ip_network("fc00::/7")
_CANONICAL_CLOUD_ORIGINS = frozenset(
    {
        ("https", "api.anthropic.com", None),
        ("https", "api.cohere.com", None),
        ("https", "api.deepseek.com", None),
        ("https", "generativelanguage.googleapis.com", None),
        ("https", "api.groq.com", None),
        ("https", "api-inference.huggingface.co", None),
        ("https", "router.huggingface.co", None),
        ("https", "api.mistral.ai", None),
        ("https", "api.moonshot.ai", None),
        ("https", "api.moonshot.cn", None),
        ("https", "api.openai.com", None),
        ("https", "openrouter.ai", None),
        ("https", "dashscope-intl.aliyuncs.com", None),
        ("https", "api.z.ai", None),
    }
)

ConsoleDestinationIdentity = tuple[
    str,
    str | None,
    str,
    ConsoleEgressClass,
]


@dataclass(frozen=True, slots=True)
class ConsoleLibraryEgressDisclosure:
    """One live-session disclosure raised by a destination transition."""

    previous_resolved_identity: ConsoleDestinationIdentity
    resolved_destination: ConsoleResolvedDestination


@dataclass(frozen=True, slots=True)
class ConsoleLibraryDestinationRuntimeState:
    """Non-durable destination state owned by one live Console session."""

    resolved_destination: ConsoleResolvedDestination | None = None
    last_resolved_identity: ConsoleDestinationIdentity | None = None
    disclosure: ConsoleLibraryEgressDisclosure | None = None
    owner_attempt_id: str | None = None
    owner_message_id: str | None = None


def fingerprint_console_provider_endpoint(provider: str, endpoint: str | None) -> str:
    """Fingerprint an endpoint path without admitting credentialed URLs."""
    if not provider or not endpoint or "?" in endpoint or "#" in endpoint:
        return ""
    from .console_project_instructions import fingerprint_provider_destination

    try:
        if urlsplit(endpoint).username is not None:
            return ""
        return fingerprint_provider_destination(provider, endpoint)
    except ValueError:
        return ""


def resolve_console_destination(
    resolution: ConsoleProviderResolution,
) -> ConsoleResolvedDestination:
    """Classify a gateway-normalized endpoint without DNS or credential hints.

    Args:
        resolution: Provider readiness result after effective endpoint resolution.

    Returns:
        A credential-free origin and, when verified, a live endpoint fingerprint.
    """
    provider = (
        resolution.provider if isinstance(resolution.provider, str) else "unknown"
    )
    model = resolution.model if isinstance(resolution.model, str) else None
    destination = _resolve_origin_destination(resolution, provider, model)
    execution_key = getattr(resolution, "execution_key", "")
    if execution_key and destination.endpoint_identity != _UNKNOWN_ENDPOINT_IDENTITY:
        selected_provider = getattr(resolution, "selected_provider", "") or provider
        destination = replace(
            destination,
            history_disclosure_fingerprint=fingerprint_console_provider_endpoint(
                f"{selected_provider}\0{execution_key}", resolution.base_url
            ),
        )
    return _with_durable_continuation(destination, resolution)


def _with_durable_continuation(
    destination: ConsoleResolvedDestination,
    resolution: ConsoleProviderResolution,
) -> ConsoleResolvedDestination:
    """Pin the continuation tuple only when a dispatch checkpoint can record it.

    Continuation durability is optional: a destination whose tuple cannot be
    validated or stored (blank or credentialed base URL, oversized identity)
    stays sendable and simply is not resumable.
    """
    protocol = getattr(resolution, "continuation_protocol", None)
    if (
        protocol is None
        or destination.endpoint_provenance
        == ConsoleEndpointProvenance.EPHEMERAL_SESSION
    ):
        return destination
    from tldw_chatbook.Chat.console_dispatch_checkpoint import (
        ConsoleDispatchCheckpointValidationError,
        dump_console_resolved_destination_json,
    )
    from tldw_chatbook.provider_registry import RECORDS_BY_KEY

    execution_key = getattr(resolution, "execution_key", None)
    base_url = resolution.base_url
    record = RECORDS_BY_KEY.get(execution_key)
    if not base_url and record is not None and record.engine_driven:
        # The engine itself sends to its record default when nothing is set.
        base_url = record.default_base_url
    durable = replace(
        destination,
        continuation_provider=execution_key,
        continuation_protocol=protocol,
        continuation_base_url=base_url,
    )
    try:
        dump_console_resolved_destination_json(durable)
    except ConsoleDispatchCheckpointValidationError:
        return destination
    return durable


def _resolve_origin_destination(
    resolution: ConsoleProviderResolution, provider: str, model: str | None
) -> ConsoleResolvedDestination:
    provenance = getattr(
        resolution,
        "endpoint_provenance",
        ConsoleEndpointProvenance.DURABLE_CONFIGURATION,
    )
    parsed = _parse_endpoint_origin(resolution.base_url)
    if parsed is None:
        return ConsoleResolvedDestination(
            provider=provider,
            model=model,
            endpoint_identity=_UNKNOWN_ENDPOINT_IDENTITY,
            egress_class=ConsoleEgressClass.UNKNOWN,
            endpoint_provenance=provenance,
        )

    scheme, hostname, port, ip = parsed
    if scheme in _LOCAL_TRANSPORT_SCHEMES:
        endpoint_identity = f"{scheme}://local"
        egress_class = ConsoleEgressClass.ON_DEVICE
    else:
        endpoint_identity = _origin_identity(scheme, hostname, port, ip)
        egress_class = _classify_origin(scheme, hostname, port, ip)
    return ConsoleResolvedDestination(
        provider=provider,
        model=model,
        endpoint_identity=endpoint_identity,
        egress_class=egress_class,
        endpoint_provenance=provenance,
    )


def update_console_library_destination_runtime(
    state: ConsoleLibraryDestinationRuntimeState,
    destination: ConsoleResolvedDestination,
    *,
    library_data_possible: bool,
) -> ConsoleLibraryDestinationRuntimeState:
    """Observe one resolved destination and update live disclosure state."""
    if not isinstance(state, ConsoleLibraryDestinationRuntimeState):
        raise TypeError("state must be ConsoleLibraryDestinationRuntimeState")
    if not isinstance(destination, ConsoleResolvedDestination):
        raise TypeError("destination must be ConsoleResolvedDestination")
    if type(library_data_possible) is not bool:
        raise TypeError("library_data_possible must be a bool")

    previous_identity = state.last_resolved_identity
    current_identity = destination.identity_key
    if previous_identity == current_identity:
        return replace(state, resolved_destination=destination)

    non_device = destination.egress_class is not ConsoleEgressClass.ON_DEVICE
    transitioned_from_device = (
        previous_identity is not None
        and previous_identity[3] is ConsoleEgressClass.ON_DEVICE
    )
    replace_existing = state.disclosure is not None
    disclosure = None
    if (
        library_data_possible
        and non_device
        and previous_identity is not None
        and (transitioned_from_device or replace_existing)
    ):
        disclosure = ConsoleLibraryEgressDisclosure(
            previous_resolved_identity=previous_identity,
            resolved_destination=destination,
        )
    return ConsoleLibraryDestinationRuntimeState(
        resolved_destination=destination,
        last_resolved_identity=current_identity,
        disclosure=disclosure,
    )


def settle_console_library_destination_runtime(
    state: ConsoleLibraryDestinationRuntimeState,
) -> ConsoleLibraryDestinationRuntimeState:
    """Clear a live disclosure while retaining the last resolved destination."""
    if not isinstance(state, ConsoleLibraryDestinationRuntimeState):
        raise TypeError("state must be ConsoleLibraryDestinationRuntimeState")
    if (
        state.disclosure is None
        and state.owner_attempt_id is None
        and state.owner_message_id is None
    ):
        return state
    return replace(
        state,
        disclosure=None,
        owner_attempt_id=None,
        owner_message_id=None,
    )


def _parse_endpoint_origin(
    raw_endpoint: object,
) -> tuple[str, str, int | None, IPv4Address | IPv6Address | None] | None:
    if not isinstance(raw_endpoint, str):
        return None
    endpoint = raw_endpoint.strip()
    if (
        not endpoint
        or len(endpoint) > 2048
        or any(
            character.isspace() or category(character) in {"Cc", "Cf"}
            for character in endpoint
        )
    ):
        return None
    try:
        parsed = urlsplit(endpoint)
        scheme = parsed.scheme.lower()
        if scheme in _LOCAL_TRANSPORT_SCHEMES:
            if not _local_transport_target_is_valid(parsed, scheme):
                return None
            return (scheme, "local", None, None)
        if (
            scheme not in _HTTP_SCHEMES
            or not parsed.hostname
            or not _userinfo_is_well_formed(parsed.netloc)
        ):
            return None
        # TASK-39137: the contract's host rule (it refuses an IPv6 zone id and
        # "localhost.."), on the host as typed; only the identity drops a dot.
        if canonical_endpoint_host(parsed.hostname.lower()) is None:
            return None
        hostname = parsed.hostname.lower().rstrip(".")
        port = parsed.port
    except (TypeError, ValueError):
        return None
    if (scheme, port) in {("http", 80), ("https", 443)}:
        port = None
    try:
        parsed_ip: IPv4Address | IPv6Address | None = ip_address(hostname)
    except ValueError:
        parsed_ip = None
    return (scheme, hostname, port, parsed_ip)


def _local_transport_target_is_valid(parsed: SplitResult, scheme: str) -> bool:
    """Return whether a local transport URL names a concrete socket target."""
    if scheme == "unix":
        return (
            not parsed.netloc
            and parsed.path.startswith("/")
            and parsed.path != "/"
            and not parsed.query
            and not parsed.fragment
        )
    if scheme != "http+unix":
        return False
    encoded_target = parsed.netloc
    try:
        decoded_target = unquote(encoded_target, errors="strict")
    except UnicodeDecodeError:
        return False
    return (
        bool(encoded_target)
        and "@" not in encoded_target
        and _percent_encoding_is_well_formed(encoded_target)
        and decoded_target.startswith("/")
        and decoded_target != "/"
        and not any(
            character.isspace() or category(character) in {"Cc", "Cf"}
            for character in decoded_target
        )
        and not parsed.fragment
    )


def _userinfo_is_well_formed(netloc: str) -> bool:
    separator_count = netloc.count("@")
    if separator_count == 0:
        return True
    if separator_count != 1:
        return False
    userinfo, hostinfo = netloc.rsplit("@", maxsplit=1)
    if not userinfo or not hostinfo:
        return False
    return _percent_encoding_is_well_formed(userinfo)


def _percent_encoding_is_well_formed(value: str) -> bool:
    for index, character in enumerate(value):
        if character == "%" and (
            index + 2 >= len(value)
            or value[index + 1] not in hexdigits
            or value[index + 2] not in hexdigits
        ):
            return False
    return True


def _origin_identity(
    scheme: str,
    hostname: str,
    port: int | None,
    ip: IPv4Address | IPv6Address | None,
) -> str:
    normalized_host = str(ip) if ip is not None else hostname
    if isinstance(ip, IPv6Address):
        normalized_host = f"[{normalized_host}]"
    netloc = normalized_host if port is None else f"{normalized_host}:{port}"
    return urlunsplit((scheme, netloc, "", "", ""))


def _classify_origin(
    scheme: str,
    hostname: str,
    port: int | None,
    ip: IPv4Address | IPv6Address | None,
) -> ConsoleEgressClass:
    if hostname == "localhost" or hostname.endswith(".localhost"):
        return ConsoleEgressClass.ON_DEVICE
    if ip is not None:
        classified_ip = ip.ipv4_mapped if isinstance(ip, IPv6Address) else None
        classified_ip = classified_ip or ip
        if classified_ip.is_loopback:
            return ConsoleEgressClass.ON_DEVICE
        if classified_ip.is_link_local:
            return ConsoleEgressClass.PRIVATE_NETWORK
        if isinstance(classified_ip, IPv4Address) and any(
            classified_ip in private_network
            for private_network in _PRIVATE_IPV4_NETWORKS
        ):
            return ConsoleEgressClass.PRIVATE_NETWORK
        if (
            isinstance(classified_ip, IPv6Address)
            and classified_ip in _UNIQUE_LOCAL_IPV6
        ):
            return ConsoleEgressClass.PRIVATE_NETWORK
        if classified_ip.is_global:
            return ConsoleEgressClass.PUBLIC_NETWORK
        return ConsoleEgressClass.UNKNOWN
    if (scheme, hostname, port) in _CANONICAL_CLOUD_ORIGINS:
        return ConsoleEgressClass.PUBLIC_NETWORK
    return ConsoleEgressClass.UNKNOWN
