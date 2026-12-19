"""Messages shared by the Lab screen and its deferred provider window."""

from textual.message import Message

from tldw_chatbook.Model_Artifacts.service import ArtifactRef


class DeferredViewsMounted(Message):
    """A lazy model-management view is ready for state hydration.

    The historical name is retained for message-handler compatibility.
    It is posted after initial llama.cpp setup and after each first-used
    pane has finished composing its descendants.
    """


class ManagedGGUFHandoffResolved(Message):
    """Report exact managed-GGUF validation to the owning Models screen."""

    def __init__(
        self,
        provider: str,
        reference: ArtifactRef,
        *,
        succeeded: bool,
        reason: str | None = None,
    ) -> None:
        """Create a path-free handoff result.

        Args:
            provider: Internal GGUF runtime key.
            reference: Exact managed identity that was validated.
            succeeded: Whether the identity was committed to the runtime.
            reason: Allowlisted failure category, never a filesystem path.
        """
        super().__init__()
        self.provider = provider
        self.reference = reference
        self.succeeded = succeeded
        self.reason = reason
