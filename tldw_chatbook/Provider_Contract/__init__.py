"""Provider types shared by Chat, Agents and LLM_Calls (TASK-36944.1).

Importing this package loads none of tldw_chatbook's Chat, DB, Agents, LLM_Calls,
UI, Widgets or Event_Handlers packages, nor config, textual, httpx or sqlite3
(``Tests/Architecture/test_agent_runtime_import_footprint.py``). Its modules hold
provider continuations, the endpoint contract, sampling parameters and thinking
blocks. This file holds the provider exceptions, which lived in
``Chat/Chat_Deps.py``; keeping them here rather than in a submodule means the
package adds no module to the boot import count (ADR-097). The old ``Chat``
module paths are aliases of these modules.
"""

# ---------------- Exceptions ----------------------------
class ChatAPIError(Exception):
    """Base exception for chat API call errors."""

    def __init__(
        self,
        message="An error occurred during the chat API call.",
        status_code=500,
        provider=None,
    ):
        self.message = message
        self.status_code = status_code  # Suggested HTTP status code for the endpoint
        self.provider = provider
        # Sanitized Console presentation is separate from diagnostic str/message.
        self.console_copy: str | None = None
        #: TASK-33621.11: ``message`` itself is the Console gateway's finished,
        #: sanitized sentence (it already names its provider and status).
        self.gateway_sentence = False
        #: TASK-33621.11: the provider refused the image input; the Console's
        #: image hint reads this verdict, never the copy's wording.
        self.image_input_rejected = False
        #: TASK-33621.26: the exact name of a tool this request sent that the
        #: provider's bad-request text blamed. The sensitive policy discards
        #: that text, so this name is all that is kept of it; never provider
        #: text (``Chat.provider_error_reason.rejected_sent_tool``).
        self.rejected_tool: str | None = None
        super().__init__(self.message)


class ChatAuthenticationError(ChatAPIError):
    """Exception for authentication issues (e.g., invalid API key)."""

    def __init__(
        self, message="Authentication failed with the chat provider.", provider=None
    ):
        super().__init__(message, status_code=401, provider=provider)  # Default to 401


class ChatConfigurationError(ChatAPIError):
    """Exception for configuration issues (e.g., missing key, invalid model).

    ``status_code`` defaults to 500 but accepts ``None`` for a failure that
    never reached the provider at all -- a client-side request-preparation
    error (task-32342). Carrying no status keeps such a failure out of every
    surface that reads one as "the provider answered".
    """

    def __init__(
        self,
        message: str = "Chat provider configuration error.",
        provider: str | None = None,
        status_code: int | None = 500,
        field: str | None = None,
    ) -> None:
        """Build a configuration failure, with or without a provider status.

        Args:
            message: Human-readable description of the misconfiguration.
            provider: Provider key the failure belongs to, when known.
            status_code: The HTTP status the provider returned, or ``None``
                when the failure never reached it -- a client-side local
                configuration or data error raised during request
                preparation. Callers that classify by status must treat
                ``None`` as "no provider verdict", not as a server error.
            field: For a request stopped by a local check, the request field
                that failed it (``"messages"``), so the user copy can name it
                without showing the message (TASK-32369).
        """
        super().__init__(message, status_code=status_code, provider=provider)
        self.field = field


class ChatBadRequestError(ChatAPIError):
    """Exception for bad requests sent to the chat provider (e.g., invalid params).

    ``status_code`` defaults to 400 but accepts the REAL 4xx: the dispatcher
    previously collapsed every 4xx into a hardcoded 400, which erased the
    difference between "our request is malformed" and "the account is out of
    money" (402/403) -- making the credit-terminal fallback trigger
    (`Agents/fallback_chain.is_credit_terminal`) unreachable with real traffic
    (TASK-25902 review C3c). The type is unchanged so existing catchers keep
    working; only the carried status got honest.
    """

    def __init__(
        self,
        message="Invalid request sent to the chat provider.",
        provider=None,
        status_code=400,
    ):
        super().__init__(message, status_code=status_code, provider=provider)


class ChatRateLimitError(ChatAPIError):
    """Exception for rate limit errors from the chat provider.

    ``retry_after`` carries the provider's own Retry-After header, in seconds,
    when one was sent and was numeric; None otherwise. Consumed by
    `Agents/model_retry.retry_delay_seconds`, which honours it over computed
    backoff (TASK-25901 AC#2 -- previously the classifier honoured the
    attribute but nothing in the stack ever set it, review I3).

    ``provider_reason`` is the provider's own explanation (which quota, when
    to retry), already bounded and scrubbed by the handler that raised it;
    Console shows it after the rate-limit category (TASK-34100.2 AC#18).
    Empty when the provider gave none.
    """

    def __init__(
        self,
        message="Rate limit exceeded with the chat provider.",
        provider=None,
        retry_after=None,
        provider_reason="",
    ):
        super().__init__(message, status_code=429, provider=provider)
        self.retry_after = retry_after
        self.provider_reason = provider_reason if isinstance(provider_reason, str) else ""


class ChatProviderError(ChatAPIError):
    """Exception for general errors reported by the chat provider API."""

    def __init__(
        self,
        message="Error received from the chat provider API.",
        status_code=502,
        provider=None,
        details=None,
    ):
        # 502 Bad Gateway often suitable for upstream errors
        self.details = details  # Store original error if available
        super().__init__(message, status_code=status_code, provider=provider)


class ChatReplyBudgetExhaustedError(ChatProviderError):
    """The model stopped on the Max tokens limit before it wrote any reply.

    A reasoning model can spend the whole budget thinking: the reply ends with
    finish_reason ``length``, no content and no tool call. TASK-33504 raised
    this for hosted presets; TASK-47844 gave it a type and raised it on the
    local OpenAI-compatible paths too. ``message`` reaches every caller (a
    summarizer too), so only ``console_copy``, the finished Console sentence,
    names where the settings are. A 400: the same request stops the same way,
    so ``Agents/model_retry`` never retries it. ``reasoning=False`` (a
    provider with no reasoning) leaves thinking and Reasoning effort out.
    """

    def __init__(
        self, display_name: str, provider: str | None = None, *, reasoning: bool = True
    ) -> None:
        lead = f"{display_name} reached the max-tokens limit before writing a reply"
        if reasoning:
            lead += (
                ": the model used its whole Max tokens budget thinking. Raise Max "
                "tokens or lower "
            )
            message = lead + "the reasoning effort, then try again."
            console = lead + "Reasoning effort (Chat settings ▸ Model and generation, "
        else:
            message = lead + ". Raise Max tokens, then try again."
            console = lead + ". Raise Max tokens (Chat settings ▸ Model and generation, "
        super().__init__(message, status_code=400, provider=provider)
        self.console_copy = console + "Ctrl+O), then send again."
        self.gateway_sentence = True


class ChatToolCallTooLargeError(ChatProviderError):
    """A streamed reply's tool-call arguments passed their size cap.

    TASK-47845 review: a server ignoring Max tokens could stream one tool
    call, or call after call, forever, its growth feeding the stall
    watchdog. A 413 that ``Agents/model_retry`` never retries (a retry can
    stream the cap again); ``message`` is the finished sentence on every
    route.
    """

    def __init__(self, limit_bytes: int, *, total: bool = False) -> None:
        what = "This reply's tool calls" if total else "Its arguments"
        together = " together" if total else ""
        message = (
            f"Tool call stopped: it was too large. {what} passed "
            f"{limit_bytes / 1_048_576:g} MB{together}, far larger than any "
            "real tool call, which usually means the server is ignoring Max "
            "tokens. Lower Max tokens or ask for a smaller change."
        )
        super().__init__(message, status_code=413)
        self.console_copy = message
        self.gateway_sentence = True


class ChatToolCallCutOffError(ChatReplyBudgetExhaustedError):
    """The model stopped on Max tokens partway through a tool call's arguments.

    PR #4319 review: a length stop counted any tool call as a reply, so the
    incomplete call ran with ``{}`` arguments on the generic route and read
    "Native local tool response is invalid." on the direct one. A subclass of
    the whole-budget-thinking stop, so every check that knows that stop holds:
    a 400, never retried, never re-sent without streaming, its sentence shown
    as written. A name that is not a plain tool name is not shown.
    """

    def __init__(self, tool_name: str, provider: str | None = None) -> None:
        plain = 0 < len(tool_name) <= 64 and all(
            char.isalnum() or char in "_.:-" for char in tool_name
        )
        name = tool_name if plain else "a tool call"
        lead = f"Stopped at Max tokens while writing {name}. Raise Max tokens"
        ChatProviderError.__init__(
            self, lead + " and try again.", status_code=400, provider=provider
        )
        self.console_copy = (
            lead + " (Chat settings ▸ Model and generation, Ctrl+O), then send again."
        )
        self.gateway_sentence = True


def length_stop_facts(payload: object) -> tuple[bool, bool]:
    """Read one OpenAI-shaped completion or stream chunk (TASK-47844).

    Args:
        payload: A decoded completion or ``data:`` chunk; anything else reads
            as neither.

    Returns:
        Whether it stopped on the token limit (finish_reason ``length``), and
        whether it carried reply content or a tool call, including the legacy
        ``choices[0].text`` and ``function_call`` shapes. Reasoning is neither.
    """
    choices = payload.get("choices") if isinstance(payload, dict) else None
    choice = choices[0] if isinstance(choices, list) and choices else None
    if not isinstance(choice, dict):
        return False, False
    part = choice.get("delta") or choice.get("message")
    part = part if isinstance(part, dict) else {}
    replied = bool(
        part.get("content")
        or part.get("tool_calls")
        or part.get("function_call")
        or choice.get("text")
    )
    return choice.get("finish_reason") == "length", replied


class ChatModelUnavailableError(ChatProviderError):
    """Provider explicitly classified this model as unavailable."""

    def __init__(
        self,
        message: str = "The requested model is unavailable.",
        provider: str | None = None,
        status_code: int | None = 404,
    ) -> None:
        """Initialize the provider's explicit model-unavailable classification.

        Args:
            message: Content-free diagnostic description.
            provider: Provider identity, when known.
            status_code: Original HTTP status, or None before HTTP dispatch.
        """
        super().__init__(message, status_code=status_code, provider=provider)


class ChatUnreadableReplyError(ChatProviderError):
    """The provider answered, but the app could not read the reply.

    TASK-34100.5.2: a successful (HTTP 200) body or stream that the reply
    parser refuses used to be raised as a 502, so the retry classifier
    re-sent it as a transient outage and Console blamed the provider. It
    carries no status -- the provider never reported a failure -- and
    ``Agents/model_retry`` treats it as terminal: asking again returns the
    same reply.
    """

    def __init__(
        self,
        message: str = "The provider's reply could not be read.",
        provider: str | None = None,
    ) -> None:
        """Build the failure; there is deliberately no ``status_code`` argument.

        Args:
            message: Content-free diagnostic; never the reply's own text.
            provider: Provider key whose reply could not be read.
        """
        super().__init__(message, status_code=None, provider=provider)


def project_provider_error(exc: BaseException, provider: str) -> ChatAPIError | None:
    """Preserve known retry semantics with content-free diagnostic bodies."""
    status = getattr(exc, "status_code", None)
    if isinstance(exc, ChatToolCallCutOffError):
        # PR #4418 review round 2: the run is marked by this type, and its
        # sentence holds only a checked tool name, so there is no body to drop.
        # Round 3: the JSON error it was raised from holds the model's argument
        # text (``.doc``), and the generic route raised it with no provider.
        exc.__context__ = None
        exc.provider = exc.provider or provider
        return exc.with_traceback(None)
    if isinstance(exc, ChatUnreadableReplyError):
        return ChatUnreadableReplyError(provider=provider)
    if isinstance(exc, ChatModelUnavailableError):
        return ChatModelUnavailableError(provider=provider, status_code=status)
    if isinstance(exc, ChatAuthenticationError):
        return ChatAuthenticationError(provider=provider)
    if isinstance(exc, ChatBadRequestError):
        projected = ChatBadRequestError(provider=provider, status_code=status)
        # TASK-34100.28 review r2 (V2-1): the request field the provider
        # blamed (a field name, never its text) -- the only way to tell a
        # 400 against a setup probe's own parameter from any other.
        param = getattr(exc, "provider_param", None)
        projected.provider_param = param if isinstance(param, str) else None
        return projected
    if isinstance(exc, ChatConfigurationError):
        return ChatConfigurationError(provider=provider, status_code=status)
    if isinstance(exc, ChatRateLimitError):
        return ChatRateLimitError(provider=provider, retry_after=exc.retry_after)
    if isinstance(exc, ChatProviderError) and status is None:
        # Preserve local validation failures across the Console worker boundary.
        return ChatProviderError(provider=provider, status_code=None)
    return None


#: Providers whose 400/404 ``model_not_found`` error code is explicit. The package
#: cannot import Chat's ``CUSTOM_OPENAI_EXECUTION_KEYS``, so it lists the custom family
#: here; ``Tests/Chat/test_custom_openai_execution_keys_constant.py`` pins the parity.
MODEL_NOT_FOUND_CODE_PROVIDERS = frozenset(
    {
        "openai",
        "groq",
        "deepseek",
        "moonshot",
        "custom-openai-api",
        "custom-openai-api-2",
        "custom-hosted",
    }
)


def model_unavailable_error(
    provider: str, status: int, payload: object
) -> ChatModelUnavailableError | None:
    """Map documented machine codes only; status and prose never suffice.

    Args:
        provider: Provider or execution identity for the response.
        status: Original HTTP response status.
        payload: Decoded provider response to classify without copying its body.

    Returns:
        A content-free model-unavailable error for an explicit supported code,
        otherwise None.
    """
    if status not in {400, 404} or not isinstance(payload, dict):
        return None
    error = payload.get("error")
    if not isinstance(error, dict):
        return None
    # The OpenAI-compatible model_not_found code is explicit. Providers with
    # ambiguous not_found_error envelopes remain terminal until a distinct
    # machine-code contract is available.
    if (
        str(provider).lower() in MODEL_NOT_FOUND_CODE_PROVIDERS
        and error.get("code") == "model_not_found"
    ):
        return ChatModelUnavailableError(provider=provider, status_code=status)
    return None


# ---------------- End of Exceptions ----------------------------
