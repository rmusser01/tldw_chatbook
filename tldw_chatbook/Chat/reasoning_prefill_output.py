"""Separate authored native reasoning input from generated display text."""

from typing import Literal


class PrefillEchoError(ValueError):
    """The provider did not satisfy its declared native echo contract."""


class PrefillOutputProjector:
    """Project generated deltas while retaining literal required replay.

    Args:
        seed: Exact accepted native reasoning input.
        echo: Qualified provider output contract.
        echo_prefix_rule: Qualified parser normalization of the echoed input.
    """

    def __init__(
        self,
        seed: str,
        echo: Literal["suffix", "full"],
        *,
        echo_prefix_rule: Literal[
            "literal", "strip_leading_ascii_whitespace"
        ] = "literal",
    ) -> None:
        if echo not in {"suffix", "full"} or echo_prefix_rule not in {
            "literal",
            "strip_leading_ascii_whitespace",
        }:
            raise ValueError("Invalid native reasoning echo contract.")
        self._seed = seed
        self._expected = (
            (
                seed.lstrip(" \t\r\n")
                if echo_prefix_rule == "strip_leading_ascii_whitespace"
                else seed
            )
            if echo == "full"
            else ""
        )
        self._matched = 0
        self._generated: list[str] = []

    def feed(self, delta: str) -> str:
        """Return only generated text, refusing a mismatched declared echo."""
        remaining = len(self._expected) - self._matched
        prefix = delta[:remaining]
        if prefix != self._expected[self._matched : self._matched + len(prefix)]:
            raise PrefillEchoError(
                "Provider reasoning echo did not match its contract."
            )
        self._matched += len(prefix)
        generated = delta[len(prefix) :]
        if generated:
            self._generated.append(generated)
        return generated

    def finish(self) -> None:
        """Require the entire declared echo to have arrived."""
        if self._matched != len(self._expected):
            raise PrefillEchoError(
                "Provider reasoning echo did not match its contract."
            )

    @property
    def continuation_text(self) -> str:
        """Return original input plus generated suffix for protected replay."""
        return self._seed + "".join(self._generated)
