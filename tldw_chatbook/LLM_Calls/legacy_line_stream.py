"""Legacy raw-line view over a hosted engine stream (TASK-32852).

The pre-ADR-062 provider handlers streamed newline-terminated ``data: ...``
lines with a trailing ``data: [DONE]\\n\\n`` sentinel, and the Console
gateway's relay still consumes exactly that shape. Providers migrated onto
:mod:`tldw_chatbook.LLM_Calls.hosted_chat` keep the consumer contract through
this shim: each engine event is re-serialized as one data line, the stream
ends with exactly one sentinel, and closing is a method forward to the
engine stream -- never a yield-after-exit -- so a consumer Stop closes the
owned response/session exactly once and without ``RuntimeError``.

Migrated defects this shape exists INSTEAD of: the old generators yielded
the sentinel inside ``finally`` (Stop raised ``generator ignored
GeneratorExit`` and postponed the response close), relayed the provider's own
``[DONE]`` and then a synthetic one (every normal completion ended with a
duplicate), and swallowed stream-read failures into synthetic error chunks.
"""

from __future__ import annotations

import json
from collections.abc import Iterator

from tldw_chatbook.LLM_Calls.hosted_chat import (
    HostedChatStream,
    HostedChatTurn,
    is_unreadable_stream_failure,
    unreadable_reply_error,
)

_DONE_SENTINEL = "data: [DONE]\n\n"


_record_terminal_usage = None  # deferred-import cache (issue #365, ADR-097 boot census)


class LegacyLineStream(Iterator[str]):
    """Re-serialize engine stream events as legacy raw SSE lines.

    With ``provider`` and ``label``, a streamed reply the parser refuses
    leaves as the shared unreadable-reply error rather than a raw protocol
    error the Console gateway would report as a retried 502
    (TASK-34100.5.2); a failed read stays as raised.
    """

    def __init__(
        self,
        stream: HostedChatStream,
        *,
        provider: str | None = None,
        label: str | None = None,
    ) -> None:
        self._stream = stream
        self._sentinel_sent = False
        self._unreadable = (provider, label or provider) if provider else None

    def __iter__(self) -> LegacyLineStream:
        return self

    def __next__(self) -> str:
        if self._sentinel_sent:
            raise StopIteration
        try:
            event = next(self._stream)
        except StopIteration:
            self._sentinel_sent = True
            # Session ledger boundary tap (issue #365): the terminal turn's
            # usage is final only at natural exhaustion; groq/deepseek/
            # mistral/openrouter streaming returns this shim BEFORE their
            # `_log_usage_metrics` funnel, so this is the only place those
            # streams record. A consumer Stop (close without exhaustion)
            # skips this -- cancelled streams undercount by policy.
            global _record_terminal_usage
            if _record_terminal_usage is None:
                from tldw_chatbook.Chat.session_usage import (
                    record_stream_terminal_usage as _record_terminal_usage,  # deferred: boot census
                )
            _record_terminal_usage(self._stream)
            return _DONE_SENTINEL
        except Exception as exc:
            if self._unreadable is None or not is_unreadable_stream_failure(exc):
                raise
            raise unreadable_reply_error(*self._unreadable) from None
        return f"data: {json.dumps(event)}\n"

    @property
    def terminal_turn(self) -> HostedChatTurn:
        """Terminal metadata after clean stream exhaustion."""
        return self._stream.terminal_turn

    def close(self) -> None:
        """Close the owned response/session pair exactly once."""
        self._stream.close()
