"""Count how often code asks Textual to run something again.

Code that waits for a layout by asking to run after the next refresh repeats
without end where no refresh lays anything out: under ``App.batch_update`` or
behind another screen (TASK-47241, TASK-55037). Such a loop shows as one owner
asking for one callback again and again.

Requests through ``call_after_refresh``, ``call_next`` and ``call_later`` are
counted, and timer callbacks, which Textual runs through ``call_next``. Not
counted: a loop inside a worker or asyncio task, one made of messages or of
``refresh(layout=True)``, and one that builds a new widget on every pass.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from typing import Any

import pytest
from textual.message_pump import MessagePump
from textual.screen import Screen


def count_requeues(monkeypatch: pytest.MonkeyPatch) -> Counter[str]:
    """Count every request to run something after refresh, next or later.

    Args:
        monkeypatch: Restores Textual's methods after the test.

    Returns:
        Requests per kind, callback and owner. The owner is the object whose
        method is asked for; for a plain function, the pump that asked.
    """
    counts: Counter[str] = Counter()

    def count(kind: str, callback: Any, sender: Any) -> None:
        while hasattr(callback, "func"):
            callback = callback.func
        name = getattr(callback, "__qualname__", type(callback).__name__)
        owner = getattr(callback, "__self__", None)
        if owner is None:
            owner = sender
        label = f"{type(owner).__name__}#{getattr(owner, 'id', None)}"
        counts[f"{kind} {name} of {label} at {id(owner):x}"] += 1

    invoke_later = Screen._invoke_later

    def after_refresh(screen: Screen, callback: Any, sender: Any) -> None:
        count("after refresh", callback, sender)
        invoke_later(screen, callback, sender)

    monkeypatch.setattr(Screen, "_invoke_later", after_refresh)
    for kind in ("call_next", "call_later"):
        original = getattr(MessagePump, kind)

        def counted(
            pump: MessagePump,
            callback: Any,
            *args: Any,
            _original: Callable[..., Any] = original,
            _kind: str = kind,
            **kwargs: Any,
        ) -> Any:
            count(_kind, callback, pump)
            return _original(pump, callback, *args, **kwargs)

        monkeypatch.setattr(MessagePump, kind, counted)
    return counts


def over_limit(counts: Counter[str], limit: int) -> list[str]:
    """Name what was asked for more than ``limit`` times, most often first.

    Args:
        counts: What :func:`count_requeues` returned.
        limit: The most requests a healthy callback makes.

    Returns:
        One line per callback and owner over the limit.
    """
    return [f"{n}x {what}" for what, n in counts.most_common() if n > limit]
