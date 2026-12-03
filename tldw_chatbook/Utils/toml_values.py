"""Select the TOML string codec without importing the exceptional encoder."""

from typing import Any


def _contains_literal_backslash_x(value: Any) -> bool:
    pending = [value]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if type(current) is str:  # Inspect builtin values without custom coercion.
            if "\\x" in current:
                return True
        elif type(current) in (dict, list, tuple):
            identity = id(current)
            if identity in seen:
                continue
            seen.add(identity)
            # Only builtin containers enter this branch; custom mappings keep the legacy route.
            pending.extend(current.values() if type(current) is dict else current)
    return False
