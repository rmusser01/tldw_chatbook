"""Pure, single-pass Prompt variable lexing and rendering.

It also states, for the dialog and the editor hint, which `{{name}}` escapes a lane holds.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from hashlib import sha256
import math
import re
import time
from typing import Literal, TypeAlias


MAX_VARIABLES = 64
MAX_VARIABLE_NAME_LENGTH = 64
APPLICATION_TTL_SECONDS = 120.0
# A prompt insert this small lands in the composer as text, not a paste token
# (TASK-34000.35). Sized so a typical prompt plus a typed question fits the
# composer's MAX_DRAFT_ROWS = 8; not a guarantee, R7.
PROMPT_INSERT_LITERAL_MAX_CHARS = 400
PROMPT_INSERT_LITERAL_MAX_LINES = 6

PromptLane: TypeAlias = Literal["system", "user"]
PromptVariableIssueCode: TypeAlias = Literal["name_too_long", "too_many_variables"]
PromptApplicationDestination: TypeAlias = Literal["replace_snapshot", "append_active"]

_COMPOSER_FINGERPRINT = re.compile(r"[0-9a-f]{64}")
_SYSTEM_FINGERPRINT = re.compile(r"sha256:[0-9a-f]{64}")


class PromptVariableValidationError(ValueError):
    """Report that a Prompt variable plan cannot be rendered safely."""


def validate_prompt_application_guards(
    *,
    destination: PromptApplicationDestination,
    target_session_id: str,
    composer_fingerprint: str | None,
    system_fingerprint: str | None,
    requires_system_fingerprint: bool,
) -> None:
    """Validate application identity without starting an application TTL.

    Args:
        destination: Composer replacement or active-draft append behavior.
        target_session_id: Exact Console session authorized by the caller.
        composer_fingerprint: Captured composer digest for replacement.
        system_fingerprint: Authorized System digest when required.
        requires_system_fingerprint: Whether the selected source has a System
            lane that requires authorization.

    Raises:
        TypeError: If the System-fingerprint requirement is not a bool.
        ValueError: If the destination, target, or fingerprints are invalid.
    """
    if type(requires_system_fingerprint) is not bool:
        raise TypeError("System fingerprint requirement must be a boolean")
    if type(destination) is not str or destination not in (
        "replace_snapshot",
        "append_active",
    ):
        raise ValueError("Prompt application destination is invalid")
    if (
        type(target_session_id) is not str
        or not target_session_id.strip()
        or target_session_id != target_session_id.strip()
    ):
        raise ValueError("Prompt application target session is invalid")

    if destination == "replace_snapshot":
        if not _is_composer_fingerprint(composer_fingerprint):
            raise ValueError("Prompt application composer fingerprint is invalid")
    elif composer_fingerprint is not None:
        raise ValueError("Append application forbids a composer fingerprint")

    if requires_system_fingerprint:
        initial_append = (
            destination == "append_active" and target_session_id == "__initial__"
        )
        if not (initial_append and system_fingerprint is None) and not _is_system_fingerprint(
            system_fingerprint
        ):
            raise ValueError("Prompt application System fingerprint is invalid")
    elif system_fingerprint is not None:
        raise ValueError("Inactive System lane forbids a System fingerprint")


@dataclass(frozen=True, slots=True)
class PromptVariableApplication:
    """Carry one guarded, memory-only Prompt application.

    Attributes:
        system_text: Final selected System payload, or ``None`` when inactive.
        user_text: Final selected User payload, or ``None`` when inactive.
        apply_system: Whether to replace the authorized System lane.
        apply_user: Whether to apply the selected User lane.
        destination: Composer replacement or active-draft append behavior.
        target_session_id: Exact Console session authorized by the caller.
        composer_fingerprint: Captured composer snapshot digest for replacement.
        system_fingerprint: Authorized System text digest when System applies.
        instructions_left_out: Lane flag: the source Prompt had a System lane
            (Instructions) that this application does not apply. A fact for
            the post-insert receipt; it carries no text.
        created_monotonic: Monotonic request creation time.
        expires_monotonic: Derived exact application expiry time.
    """

    system_text: str | None = field(repr=False)
    user_text: str | None = field(repr=False)
    apply_system: bool
    apply_user: bool
    destination: PromptApplicationDestination
    target_session_id: str
    composer_fingerprint: str | None = field(repr=False)
    system_fingerprint: str | None = field(repr=False)
    instructions_left_out: bool = False
    created_monotonic: float = field(default_factory=time.monotonic)
    expires_monotonic: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if (
            type(self.apply_system) is not bool
            or type(self.apply_user) is not bool
            or type(self.instructions_left_out) is not bool
        ):
            raise TypeError("Prompt application lane flags must be booleans")
        if not self.apply_system and not self.apply_user:
            raise ValueError("Prompt application requires at least one lane")
        if self.instructions_left_out and self.apply_system:
            raise ValueError(
                "Prompt application cannot both apply and leave out Instructions"
            )
        _validate_lane_payload("System", self.system_text, self.apply_system)
        _validate_lane_payload("User", self.user_text, self.apply_user)
        validate_prompt_application_guards(
            destination=self.destination,
            target_session_id=self.target_session_id,
            composer_fingerprint=self.composer_fingerprint,
            system_fingerprint=self.system_fingerprint,
            requires_system_fingerprint=self.apply_system,
        )

        created = _finite_monotonic(
            self.created_monotonic,
            message="Prompt application creation time is invalid",
        )
        expires = created + APPLICATION_TTL_SECONDS
        if not math.isfinite(expires):
            raise ValueError("Prompt application creation time is invalid")
        object.__setattr__(self, "created_monotonic", created)
        object.__setattr__(self, "expires_monotonic", expires)

    def is_expired(self, *, now_monotonic: float | None = None) -> bool:
        """Return whether the application reached its exact expiry boundary.

        Args:
            now_monotonic: Caller-supplied monotonic time, or the current clock.

        Returns:
            ``True`` when current time is at or beyond the stored expiry.

        Raises:
            ValueError: If the supplied/current monotonic time is not finite.
        """
        now = time.monotonic() if now_monotonic is None else now_monotonic
        current = _finite_monotonic(
            now,
            message="Prompt application current monotonic time is invalid",
        )
        return current >= self.expires_monotonic


def escaped_variable_names(*lanes: str | None) -> tuple[str, ...]:
    """Return the names a lane writes as ``{{name}}``, which insert literally.

    The walk uses the ADR-310 lexer's own rules, so it agrees with rendering:
    ``{{`` followed by a valid variable name and ``}`` (``{{name}}`` or
    ``{{name}``) is an escape of that name; ``{{"key": ...}}``, ``{{ name }}``
    and ``{{{name}}}`` (a variable inside literal braces) are not. Used by the
    shared dialog's notice and the Prompts editor hint, never by a
    notification.

    Args:
        *lanes: Lane texts in System-then-User order; ``None`` lanes are
            skipped.

    Returns:
        Unique escaped names in first-occurrence order across the lanes.

    Raises:
        TypeError: If a lane is neither text nor ``None``.
    """
    names: dict[str, None] = {}
    for text in lanes:
        if text is None:
            continue
        if not isinstance(text, str):
            raise TypeError("Prompt lane must be text")
        # TASK-34000.35 final review M5: the Prompts editor runs this on every
        # keystroke, and the walk below is pure Python per character. An
        # escape needs "{{", which most prompts never write, so one C-speed
        # ``in`` skips the walk for a lane without it.
        if "{{" in text:
            _collect_escaped_names(text, names)
    return tuple(names)


def _collect_escaped_names(text: str, names: dict[str, None]) -> None:
    """Add the names ``text`` writes as ``{{name}}`` to ``names``, in order."""
    index = 0
    while index < len(text):
        if text.startswith("{{", index):
            escaped = _variable_at(text, index + 1)
            if escaped is None:
                index += 2
                continue
            name, end = escaped
            names.setdefault(name, None)
            index = end + 1 if text.startswith("}", end) else end
            continue
        if text.startswith("}}", index):
            index += 2
            continue
        if text[index] == "{":
            variable = _variable_at(text, index)
            if variable is not None:
                index = variable[1]
                continue
        index += 1


def _escape_copy(name: str) -> str:
    return "{{" + name + "}}"


def _single_brace_copy(name: str) -> str:
    return "{" + name + "}"


_SINGLE_BRACES = "will be inserted with single braces"


def literal_brace_notice_detail(names: tuple[str, ...]) -> str:
    """Return the full escape notice, every name listed (the dialog tooltip).

    Args:
        names: Escaped names from :func:`escaped_variable_names`.

    Returns:
        ``{{a}}, {{b}} will be inserted as {a}, {b}``, or ``""`` for no names.
    """
    if not names:
        return ""
    escapes = ", ".join(_escape_copy(name) for name in names)
    literals = ", ".join(_single_brace_copy(name) for name in names)
    return f"{escapes} will be inserted as {literals}"


def literal_brace_notice(names: tuple[str, ...], *, width: int, rows: int) -> str:
    """Return the shared dialog's escape notice, sized to be painted whole.

    Tries, in order: every name listed (two at most); the first two names
    and ``+N more``; the first name alone; a count. The first form that
    word-wraps into ``rows`` rows of ``width`` cells wins, and a name wider
    than a row is never listed (it would be folded mid-name). The count form
    is the last resort. :func:`literal_brace_notice_detail` carries the full
    list for a tooltip.

    Args:
        names: Escaped names from :func:`escaped_variable_names`.
        width: Cells per row the notice is guaranteed (the dialog's floor).
        rows: Rows the notice may use.

    Returns:
        The notice, or ``""`` when there is no escape.
    """
    if not names:
        return ""
    count = len(names)
    first = _escape_copy(names[0])
    forms: list[str] = []
    if count <= 2:
        forms.append(literal_brace_notice_detail(names))
    else:
        forms.append(
            f"{first}, {_escape_copy(names[1])} +{count - 2} more {_SINGLE_BRACES}"
        )
    forms.append(
        f"{first} {_SINGLE_BRACES}"
        if count == 1
        else f"{first} +{count - 1} more {_SINGLE_BRACES}"
    )
    for form in forms:
        if _wraps_within(form, width=width, rows=rows):
            return form
    noun = "name" if count == 1 else "names"
    return f"{count} double-brace {noun} {_SINGLE_BRACES}"


def _wraps_within(text: str, *, width: int, rows: int) -> bool:
    used, line = 1, 0
    for word in text.split(" "):
        if len(word) > width:
            return False
        if line == 0:
            line = len(word)
        elif line + 1 + len(word) <= width:
            line += 1 + len(word)
        else:
            used += 1
            line = len(word)
    return used <= rows


def literal_brace_hint(names: tuple[str, ...]) -> str:
    """Return the Prompts editor's authoring hint for ``{{name}}`` escapes.

    Args:
        names: Escaped names from :func:`escaped_variable_names`; the hint
            names the first.

    Returns:
        The hint, or ``""`` when there is no escape.
    """
    if not names:
        return ""
    escape = _escape_copy(names[0])
    single = _single_brace_copy(names[0])
    return (
        f"{escape} is inserted as the literal text {single}; write {single} "
        "with single braces to be asked for a value."
    )


def prompt_insert_receipt(
    *,
    placeholder_count: int,
    instructions_left_out: bool,
    expand_key: str | None = None,
) -> str | None:
    """Return Console's post-insert receipt, which counts and names nothing.

    The receipt is a notification, so under ADR-310 it carries no variable or
    lane content: only a placeholder count and the Instructions lane flag.

    Args:
        placeholder_count: Unique ``{name}`` placeholders left in the inserted
            User text.
        instructions_left_out: Whether the Prompt's Instructions (System
            lane) were not applied.
        expand_key: The composer's expand-key label when the insert landed
            as a collapsed paste token, so the placeholders are inside it;
            ``None`` when it landed as visible text.

    Returns:
        The receipt, or ``None`` when there is nothing to say.

    Raises:
        TypeError: If the count is not an int, the flag is not a bool, or
            the expand key is not text.
        ValueError: If the count is negative or the expand key is blank.
    """
    if type(placeholder_count) is not int:
        raise TypeError("Placeholder count must be an integer")
    if placeholder_count < 0:
        raise ValueError("Placeholder count cannot be negative")
    if type(instructions_left_out) is not bool:
        raise TypeError("Instructions flag must be a boolean")
    if expand_key is not None and type(expand_key) is not str:
        raise TypeError("Expand key must be text")
    if expand_key is not None and not expand_key.strip():
        raise ValueError("Expand key cannot be blank")
    where = (
        "shown in the composer"
        if expand_key is None
        else f"inside the pasted text ({expand_key} expand)"
    )
    parts = ["Prompt inserted"]
    if placeholder_count == 1:
        parts.append(f"1 placeholder was left unfilled — it's {where}")
    elif placeholder_count > 1:
        parts.append(
            f"{placeholder_count} placeholders were left unfilled — they're "
            f"{where}"
        )
    if instructions_left_out:
        parts.append("Instructions not applied")
    return " · ".join(parts) if len(parts) > 1 else None


def prompt_insert_fits_literal(text: str) -> bool:
    """Return whether a prompt insert is small enough to land as plain text.

    One final line break ends the last line; it does not start a new one.

    Args:
        text: The User payload about to be inserted into the composer.

    Returns:
        ``True`` for at most ``PROMPT_INSERT_LITERAL_MAX_LINES`` lines and
        ``PROMPT_INSERT_LITERAL_MAX_CHARS`` characters.
    """
    line_breaks = text.count("\n") - (1 if text.endswith("\n") else 0)
    return (
        len(text) <= PROMPT_INSERT_LITERAL_MAX_CHARS
        and line_breaks < PROMPT_INSERT_LITERAL_MAX_LINES
    )


def unique_placeholder_count(text: str) -> int:
    """Count the distinct ``{name}`` placeholders in inserted text.

    The receipt counts what the composer now holds, so unlike a render plan
    this ignores the 64-character and 64-name limits: a 65-character name
    counts, and 70 names count 70. Escapes and invalid names follow the
    ADR-310 lexer, so ``{{name}}`` and ``{ name }`` count nothing.

    Args:
        text: The User payload the composer received.

    Returns:
        The number of distinct valid placeholder names.
    """
    tokens = _lex_lane(text, "user", {}, []).tokens
    return len({token.name for token in tokens if isinstance(token, _VariableToken)})


def fingerprint_system_text(text: str) -> str:
    """Return the existing canonical one-way System text fingerprint.

    Args:
        text: Exact current System text, including blank text.

    Returns:
        ``sha256:`` followed by the full lowercase hexadecimal digest.

    Raises:
        TypeError: If ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError("System fingerprint input must be text")
    return f"sha256:{sha256(text.encode('utf-8')).hexdigest()}"


def _validate_lane_payload(
    lane: str,
    payload: str | None,
    applies: bool,
) -> None:
    if applies:
        if payload is None:
            raise ValueError(f"{lane} payload is required for an active lane")
        if not isinstance(payload, str):
            raise TypeError(f"{lane} payload must be text")
    elif payload is not None:
        raise ValueError(f"{lane} payload must be absent for an inactive lane")


def _is_composer_fingerprint(value: object) -> bool:
    return isinstance(value, str) and _COMPOSER_FINGERPRINT.fullmatch(value) is not None


def _is_system_fingerprint(value: object) -> bool:
    return isinstance(value, str) and _SYSTEM_FINGERPRINT.fullmatch(value) is not None


def _finite_monotonic(value: object, *, message: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError(message)
    return float(value)


@dataclass(frozen=True, slots=True)
class PromptVariableSpec:
    """Describe one unique variable and its active lanes.

    Attributes:
        name: Exact, case-sensitive variable name.
        lanes: Active lanes containing the variable, in System/User order.
    """

    name: str = field(repr=False)
    lanes: tuple[PromptLane, ...]


@dataclass(frozen=True, slots=True)
class PromptVariableIssue:
    """Describe a bounded validation issue without retaining Prompt content.

    Attributes:
        code: Stable category for the violated limit.
        lane: Active lane containing the first offending placeholder.
        position: Character offset of that placeholder within its lane.
    """

    code: PromptVariableIssueCode
    lane: PromptLane
    position: int


@dataclass(frozen=True, slots=True)
class RenderedPromptLanes:
    """Hold rendered active lanes while hiding their content from representations.

    Attributes:
        system_text: Rendered System lane, or ``None`` when inactive.
        user_text: Rendered User lane, or ``None`` when inactive.
    """

    system_text: str | None = field(repr=False)
    user_text: str | None = field(repr=False)


@dataclass(frozen=True, slots=True)
class _LiteralToken:
    text: str


@dataclass(frozen=True, slots=True)
class _VariableToken:
    name: str


_Token: TypeAlias = _LiteralToken | _VariableToken


@dataclass(frozen=True, slots=True)
class _LanePlan:
    tokens: tuple[_Token, ...]


@dataclass(frozen=True, slots=True)
class PromptVariablePlan:
    """Store an immutable tokenized render plan for active Prompt lanes.

    Attributes:
        variables: Unique variable specifications in first-occurrence order.
        issues: Bounded validation issues that prevent interpolated rendering.
    """

    variables: tuple[PromptVariableSpec, ...]
    issues: tuple[PromptVariableIssue, ...]
    _system: _LanePlan | None = field(repr=False)
    _user: _LanePlan | None = field(repr=False)

    @property
    def is_valid(self) -> bool:
        """Return whether the plan may be rendered."""
        return not self.issues

    def render(self, values: Mapping[str, str]) -> RenderedPromptLanes:
        """Render active lanes once using exact shared variable values.

        Args:
            values: Ephemeral values keyed by exact variable name. Blank values
                are valid; every variable must have an explicit entry.

        Returns:
            The rendered System and User lane text.

        Raises:
            PromptVariableValidationError: If the plan violates a limit, a
                variable value is missing, or a supplied value is not text.
        """
        if self.issues:
            raise PromptVariableValidationError(
                "Prompt variable plan has validation issues"
            )
        if any(variable.name not in values for variable in self.variables):
            raise PromptVariableValidationError(
                "Prompt variable plan has missing values"
            )
        if any(
            not isinstance(values[variable.name], str) for variable in self.variables
        ):
            raise PromptVariableValidationError("Prompt variable values must be text")
        return RenderedPromptLanes(
            system_text=_render_lane(self._system, values),
            user_text=_render_lane(self._user, values),
        )


def compile_prompt_variables(
    *,
    system_text: str | None = None,
    user_text: str | None = None,
) -> PromptVariablePlan:
    """Compile active Prompt lanes into a deterministic single-pass render plan.

    ``None`` marks a lane inactive; an empty string is an active blank lane.
    Variables are ordered by first occurrence in System text, then User text.

    Args:
        system_text: Active System lane text, or ``None``.
        user_text: Active User lane text, or ``None``.

    Returns:
        An immutable plan containing tokens, variable specifications, and any
        explicit limit issue.

    Raises:
        TypeError: If an active lane value is not text.
    """
    if system_text is not None and not isinstance(system_text, str):
        raise TypeError("Active System lane must be text")
    if user_text is not None and not isinstance(user_text, str):
        raise TypeError("Active User lane must be text")

    lane_uses: dict[str, list[PromptLane]] = {}
    issues: list[PromptVariableIssue] = []
    system = (
        _lex_lane(system_text, "system", lane_uses, issues)
        if system_text is not None
        else None
    )
    user = (
        _lex_lane(user_text, "user", lane_uses, issues)
        if user_text is not None
        else None
    )
    variables = tuple(
        PromptVariableSpec(name=name, lanes=tuple(lanes))
        for name, lanes in lane_uses.items()
    )
    return PromptVariablePlan(
        variables=variables,
        issues=tuple(issues),
        _system=system,
        _user=user,
    )


def _lex_lane(
    text: str,
    lane: PromptLane,
    lane_uses: dict[str, list[PromptLane]],
    issues: list[PromptVariableIssue],
) -> _LanePlan:
    tokens: list[_Token] = []
    literal: list[str] = []
    index = 0

    def flush_literal() -> None:
        if literal:
            tokens.append(_LiteralToken("".join(literal)))
            literal.clear()

    while index < len(text):
        if text.startswith("{{", index):
            literal.append("{")
            index += 2
            continue
        if text.startswith("}}", index):
            literal.append("}")
            index += 2
            continue
        if text[index] != "{":
            literal.append(text[index])
            index += 1
            continue

        variable = _variable_at(text, index)
        if variable is None:
            literal.append("{")
            index += 1
            continue

        name, end = variable
        flush_literal()
        tokens.append(_VariableToken(name))
        _register_variable(name, lane, index, lane_uses, issues)
        index = end

    flush_literal()
    return _LanePlan(tuple(tokens))


def _variable_at(text: str, opening: int) -> tuple[str, int] | None:
    name_start = opening + 1
    if name_start >= len(text) or not _is_name_start(text[name_start]):
        return None

    cursor = name_start + 1
    while cursor < len(text) and _is_name_continue(text[cursor]):
        cursor += 1
    if cursor >= len(text) or text[cursor] != "}":
        return None
    return text[name_start:cursor], cursor + 1


def _register_variable(
    name: str,
    lane: PromptLane,
    position: int,
    lane_uses: dict[str, list[PromptLane]],
    issues: list[PromptVariableIssue],
) -> None:
    if len(name) > MAX_VARIABLE_NAME_LENGTH:
        if not issues:
            issues.append(PromptVariableIssue("name_too_long", lane, position))
        return

    lanes = lane_uses.get(name)
    if lanes is not None:
        if lane not in lanes:
            lanes.append(lane)
        return
    if issues:
        return
    if len(lane_uses) == MAX_VARIABLES:
        issues.append(PromptVariableIssue("too_many_variables", lane, position))
        return
    lane_uses[name] = [lane]


def _render_lane(
    lane: _LanePlan | None,
    values: Mapping[str, str],
) -> str | None:
    if lane is None:
        return None
    return "".join(
        token.text if isinstance(token, _LiteralToken) else values[token.name]
        for token in lane.tokens
    )


def _is_name_start(character: str) -> bool:
    return character == "_" or "A" <= character <= "Z" or "a" <= character <= "z"


def _is_name_continue(character: str) -> bool:
    return _is_name_start(character) or "0" <= character <= "9"
