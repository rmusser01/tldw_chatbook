from __future__ import annotations

from copy import deepcopy
from dataclasses import FrozenInstanceError, fields, replace
import logging
import time
from typing import Any

import pytest
from hypothesis import given, settings, strategies as st

from tldw_chatbook.Prompt_Management.prompt_variables import (
    APPLICATION_TTL_SECONDS,
    MAX_VARIABLE_NAME_LENGTH,
    MAX_VARIABLES,
    PromptVariableApplication,
    PromptVariableValidationError,
    compile_prompt_variables,
    fingerprint_system_text,
)


_COMPOSER_FINGERPRINT = "a" * 64
_SYSTEM_FINGERPRINT = "sha256:" + "b" * 64


def _application(**overrides: Any) -> PromptVariableApplication:
    values: dict[str, Any] = {
        "system_text": "private rendered system",
        "user_text": "private rendered user",
        "apply_system": True,
        "apply_user": True,
        "destination": "replace_snapshot",
        "target_session_id": "session-1",
        "composer_fingerprint": _COMPOSER_FINGERPRINT,
        "system_fingerprint": _SYSTEM_FINGERPRINT,
        "created_monotonic": 10.0,
    }
    values.update(overrides)
    return PromptVariableApplication(**values)


@pytest.mark.parametrize(
    ("source", "values", "expected_names", "expected_rendered"),
    [
        ("{name}", {"name": "X"}, ("name",), "X"),
        (
            "{Name}{name}",
            {"Name": "UPPER", "name": "lower"},
            ("Name", "name"),
            "UPPERlower",
        ),
        ("{name}{name}", {"name": "X"}, ("name",), "XX"),
        ("{{name}}", {}, (), "{name}"),
        ("{{{name}}}", {"name": "X"}, ("name",), "{X}"),
        ("{{name}", {}, (), "{name}"),
        ("{name}}", {"name": "X"}, ("name",), "X}"),
        ("{}", {}, (), "{}"),
        ("{1name}", {}, (), "{1name}"),
        ("{first-name}", {}, (), "{first-name}"),
        ("{ name }", {}, (), "{ name }"),
        ('{{"key": "{name}"}}', {"name": "X"}, ("name",), '{"key": "X"}'),
        ('{"key": "value"}', {}, (), '{"key": "value"}'),
        ('{"key": "{name}"}', {"name": "X"}, ("name",), '{"key": "X"}'),
        (
            "<customer>{name}</customer>",
            {"name": "X"},
            ("name",),
            "<customer>X</customer>",
        ),
        ("{outer {name}}", {"name": "X"}, ("name",), "{outer X}"),
        ("{name", {}, (), "{name"),
        ("name}", {}, (), "name}"),
    ],
)
def test_adr_053_grammar_truth_table(
    source: str,
    values: dict[str, str],
    expected_names: tuple[str, ...],
    expected_rendered: str,
) -> None:
    plan = compile_prompt_variables(user_text=source)

    assert tuple(variable.name for variable in plan.variables) == expected_names
    assert plan.issues == ()
    assert plan.render(values).user_text == expected_rendered


def test_variables_are_shared_in_system_then_user_first_occurrence_order() -> None:
    plan = compile_prompt_variables(
        system_text="{shared} {SystemOnly} {shared}",
        user_text="{user_only} {shared} {systemonly}",
    )

    assert tuple((variable.name, variable.lanes) for variable in plan.variables) == (
        ("shared", ("system", "user")),
        ("SystemOnly", ("system",)),
        ("user_only", ("user",)),
        ("systemonly", ("user",)),
    )
    rendered = plan.render(
        {
            "shared": "S",
            "SystemOnly": "A",
            "user_only": "B",
            "systemonly": "C",
        }
    )
    assert rendered.system_text == "S A S"
    assert rendered.user_text == "B S C"


def test_blank_variable_values_are_valid() -> None:
    plan = compile_prompt_variables(system_text="before{name}after")

    assert plan.render({"name": ""}).system_text == "beforeafter"


def test_braces_introduced_by_a_value_are_never_reparsed() -> None:
    plan = compile_prompt_variables(user_text="{name}")

    rendered = plan.render({"name": "{other} and {{literal}}"})

    assert rendered.user_text == "{other} and {{literal}}"


@settings(max_examples=150, deadline=None, derandomize=True)
@given(
    st.text(
        alphabet=st.characters(
            blacklist_categories=("Cs",),
            blacklist_characters=("\x00",),
        ),
        max_size=256,
    )
)
def test_extraction_and_rendering_are_deterministic_and_non_mutating(
    source: str,
) -> None:
    source_before = source[:]
    first = compile_prompt_variables(user_text=source)
    second = compile_prompt_variables(user_text=source)
    values = {
        variable.name: f"<{index}>" for index, variable in enumerate(first.variables)
    }
    values_before = deepcopy(values)

    assert first == second
    if not first.issues:
        first_rendered = first.render(values)
        assert first_rendered == second.render(values)
    assert source == source_before
    assert values == values_before


_VALID_NAME = st.from_regex(r"[A-Za-z_][A-Za-z0-9_]{0,31}", fullmatch=True)


@settings(max_examples=80, deadline=None, derandomize=True)
@given(_VALID_NAME)
def test_escape_decoding_cannot_reveal_an_inner_placeholder(name: str) -> None:
    plan = compile_prompt_variables(user_text="{{" + name + "}}")

    assert plan.variables == ()
    assert plan.render({}).user_text == "{" + name + "}"


@settings(max_examples=100, deadline=None, derandomize=True)
@given(
    st.text(
        alphabet=st.characters(
            blacklist_categories=("Cs",),
            blacklist_characters=("\x00",),
        ),
        max_size=256,
    )
)
def test_rendered_values_are_opaque(value: str) -> None:
    plan = compile_prompt_variables(user_text="before {slot} after")

    assert plan.render({"slot": value}).user_text == f"before {value} after"


def test_exactly_sixty_four_unique_variables_are_renderable() -> None:
    source = "".join(f"{{v{index}}}" for index in range(MAX_VARIABLES))
    values = {f"v{index}": str(index) for index in range(MAX_VARIABLES)}
    plan = compile_prompt_variables(user_text=source)

    assert len(plan.variables) == MAX_VARIABLES
    assert plan.issues == ()
    assert plan.render(values).user_text == "".join(
        str(index) for index in range(MAX_VARIABLES)
    )


def test_first_excess_unique_variable_is_an_explicit_validation_issue() -> None:
    allowed = "".join(f"{{v{index}}}" for index in range(MAX_VARIABLES))
    source = allowed + "{excess}{later}"
    plan = compile_prompt_variables(user_text=source)

    assert tuple(issue.code for issue in plan.issues) == ("too_many_variables",)
    assert plan.issues[0].lane == "user"
    assert plan.issues[0].position == len(allowed)
    with pytest.raises(PromptVariableValidationError, match="validation issues"):
        plan.render({variable.name: "x" for variable in plan.variables})


def test_sixty_four_character_name_is_renderable() -> None:
    name = "a" * MAX_VARIABLE_NAME_LENGTH
    plan = compile_prompt_variables(user_text="{" + name + "}")

    assert tuple(variable.name for variable in plan.variables) == (name,)
    assert plan.issues == ()
    assert plan.render({name: "X"}).user_text == "X"


def test_first_overlong_name_is_an_explicit_validation_issue() -> None:
    name = "a" * (MAX_VARIABLE_NAME_LENGTH + 1)
    plan = compile_prompt_variables(user_text="{" + name + "}{valid}")

    assert tuple(issue.code for issue in plan.issues) == ("name_too_long",)
    assert plan.issues[0].lane == "user"
    assert plan.issues[0].position == 0
    with pytest.raises(PromptVariableValidationError, match="validation issues"):
        plan.render({})


def test_render_requires_an_explicit_value_for_every_variable() -> None:
    plan = compile_prompt_variables(user_text="{required}")

    with pytest.raises(PromptVariableValidationError, match="missing values"):
        plan.render({})


def test_inactive_lanes_are_absent_from_the_rendered_result() -> None:
    plan = compile_prompt_variables(user_text="hello")

    rendered = plan.render({})

    assert rendered.system_text is None
    assert rendered.user_text == "hello"


def test_plan_and_rendered_lane_representations_hide_prompt_content() -> None:
    plan = compile_prompt_variables(
        system_text="private source {secret_name}",
        user_text="another private source",
    )
    rendered = plan.render({"secret_name": "private value"})

    assert "secret_name" not in repr(plan)
    assert "private source" not in repr(plan)
    assert "private value" not in repr(rendered)
    assert "another private source" not in repr(rendered)


def test_prompt_application_contains_only_the_guarded_final_payload() -> None:
    application = _application()

    assert tuple(item.name for item in fields(application)) == (
        "system_text",
        "user_text",
        "apply_system",
        "apply_user",
        "destination",
        "target_session_id",
        "composer_fingerprint",
        "system_fingerprint",
        # TASK-34000.35: one more lane flag (ADR-310 lists "lane flags" among an application's contents); never values or source text.
        "instructions_left_out",
        "created_monotonic",
        "expires_monotonic",
    )
    assert application.system_text == "private rendered system"
    assert application.user_text == "private rendered user"
    assert not hasattr(application, "__dict__")
    for forbidden in (
        "values",
        "variable_values",
        "source_body",
        "system_source",
        "user_source",
        "to_dict",
        "serialize",
        "persist",
    ):
        assert not hasattr(application, forbidden)
    with pytest.raises(FrozenInstanceError):
        application.apply_user = False  # type: ignore[misc]


def test_prompt_application_hides_payloads_and_fingerprints_from_repr() -> None:
    application = _application()
    rendered = repr(application)

    assert "private rendered system" not in rendered
    assert "private rendered user" not in rendered
    assert _COMPOSER_FINGERPRINT not in rendered
    assert _SYSTEM_FINGERPRINT not in rendered


def test_blank_selected_final_payloads_are_valid() -> None:
    application = _application(system_text="", user_text="")

    assert application.system_text == ""
    assert application.user_text == ""


def test_system_only_replace_is_a_valid_application() -> None:
    application = _application(
        user_text=None,
        apply_user=False,
    )

    assert application.apply_system is True
    assert application.system_text == "private rendered system"
    assert application.apply_user is False
    assert application.user_text is None
    assert application.composer_fingerprint == _COMPOSER_FINGERPRINT


@pytest.mark.parametrize("field_name", ["apply_system", "apply_user"])
@pytest.mark.parametrize("value", [0, 1, None, "true"])
def test_prompt_application_lane_flags_require_true_booleans(
    field_name: str,
    value: object,
) -> None:
    with pytest.raises(TypeError, match="lane flags must be booleans"):
        _application(**{field_name: value})


def test_prompt_application_requires_at_least_one_active_lane() -> None:
    with pytest.raises(ValueError, match="at least one lane"):
        _application(
            system_text=None,
            user_text=None,
            apply_system=False,
            apply_user=False,
            system_fingerprint=None,
        )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"system_text": None}, "System payload"),
        (
            {
                "system_text": "inactive body",
                "apply_system": False,
                "system_fingerprint": None,
            },
            "System payload",
        ),
        ({"user_text": None}, "User payload"),
        ({"user_text": "inactive body", "apply_user": False}, "User payload"),
    ],
)
def test_prompt_application_payload_presence_matches_lane_flags(
    overrides: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        _application(**overrides)


@pytest.mark.parametrize("payload_field", ["system_text", "user_text"])
def test_prompt_application_active_payloads_must_be_text(
    payload_field: str,
) -> None:
    with pytest.raises(TypeError, match="payload must be text"):
        _application(**{payload_field: object()})


@pytest.mark.parametrize("destination", ["", "replace", "append", None, 1, []])
def test_prompt_application_rejects_unknown_destinations(destination: object) -> None:
    with pytest.raises(ValueError, match="destination"):
        _application(destination=destination)


def test_replace_requires_a_composer_fingerprint() -> None:
    with pytest.raises(ValueError, match="composer fingerprint"):
        _application(composer_fingerprint=None)


def test_append_forbids_a_composer_fingerprint() -> None:
    with pytest.raises(ValueError, match="composer fingerprint"):
        _application(
            destination="append_active",
            composer_fingerprint=_COMPOSER_FINGERPRINT,
        )


def test_append_without_a_composer_fingerprint_is_valid() -> None:
    application = _application(
        destination="append_active",
        composer_fingerprint=None,
    )

    assert application.destination == "append_active"
    assert application.composer_fingerprint is None


def test_system_fingerprint_is_required_exactly_when_system_applies() -> None:
    with pytest.raises(ValueError, match="System fingerprint"):
        _application(system_fingerprint=None)
    with pytest.raises(ValueError, match="System fingerprint"):
        _application(
            system_text=None,
            apply_system=False,
            system_fingerprint=_SYSTEM_FINGERPRINT,
        )


@pytest.mark.parametrize(
    "target_session_id",
    ["", "   ", " session-1", "session-1 ", None, 1],
)
def test_prompt_application_requires_a_target_session_id(
    target_session_id: object,
) -> None:
    with pytest.raises(ValueError, match="target session"):
        _application(target_session_id=target_session_id)


@pytest.mark.parametrize(
    "composer_fingerprint",
    ["", "a" * 63, "a" * 65, "A" * 64, "sha256:" + "a" * 64, None, 1],
)
def test_replace_requires_the_real_composer_fingerprint_shape(
    composer_fingerprint: object,
) -> None:
    with pytest.raises(ValueError, match="composer fingerprint"):
        _application(composer_fingerprint=composer_fingerprint)


@pytest.mark.parametrize(
    "system_fingerprint",
    ["", "b" * 64, "sha256:" + "b" * 63, "sha256:" + "B" * 64, None, 1],
)
def test_system_lane_requires_the_real_system_fingerprint_shape(
    system_fingerprint: object,
) -> None:
    with pytest.raises(ValueError, match="System fingerprint"):
        _application(system_fingerprint=system_fingerprint)


@pytest.mark.parametrize(
    "created_monotonic",
    [float("nan"), float("inf"), float("-inf"), True, "10"],
)
def test_prompt_application_requires_finite_monotonic_creation_time(
    created_monotonic: object,
) -> None:
    with pytest.raises(ValueError, match="creation time"):
        _application(created_monotonic=created_monotonic)


def test_prompt_application_derives_exact_expiry_and_expires_at_boundary() -> None:
    application = _application(created_monotonic=75.25)

    assert application.expires_monotonic == 75.25 + APPLICATION_TTL_SECONDS
    assert application.is_expired(now_monotonic=195.249999) is False
    assert application.is_expired(now_monotonic=195.25) is True
    assert application.is_expired(now_monotonic=196.0) is True


def test_prompt_application_uses_current_monotonic_time_by_default() -> None:
    before = time.monotonic()
    application = PromptVariableApplication(
        system_text=None,
        user_text="payload",
        apply_system=False,
        apply_user=True,
        destination="append_active",
        target_session_id="session-1",
        composer_fingerprint=None,
        system_fingerprint=None,
    )
    after = time.monotonic()

    assert before <= application.created_monotonic <= after


def test_prompt_application_expiry_uses_current_or_injected_caller_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    application = _application(created_monotonic=10.0)
    monkeypatch.setattr(
        "tldw_chatbook.Prompt_Management.prompt_variables.time.monotonic",
        lambda: 130.0,
    )

    assert application.is_expired() is True
    assert application.is_expired(now_monotonic=129.999) is False
    with pytest.raises(ValueError, match="current monotonic time"):
        application.is_expired(now_monotonic=float("nan"))


def test_system_fingerprint_is_one_way_and_uses_the_real_shape() -> None:
    secret = "SYSTEM-BODY-SECRET-4d781"
    fingerprint = fingerprint_system_text(secret)

    assert fingerprint.startswith("sha256:")
    assert len(fingerprint) == 71
    assert secret not in fingerprint
    with pytest.raises(TypeError, match="System fingerprint input"):
        fingerprint_system_text(1)  # type: ignore[arg-type]


def test_application_validation_and_expiry_never_log_or_raise_payload(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "PROMPT-APPLICATION-SECRET-99cb"
    caplog.set_level(logging.DEBUG)
    application = _application(system_text=secret, user_text=secret)

    assert application.is_expired(now_monotonic=application.expires_monotonic)
    with pytest.raises(ValueError) as caught:
        replace(application, destination="invalid")

    assert secret not in str(caught.value)
    assert secret not in caplog.text


# --- TASK-34000.35 (L-26): say what {{name}} does, and what was left out ---


@pytest.mark.parametrize(
    ("lanes", "expected"),
    [
        (("Summarize: {{notes}}",), ("notes",)),
        (("x {{a}} {{b}} {{a}}",), ("a", "b")),
        (("{{name}",), ("name",)),
        (('{{"key": "value"}}',), ()),
        (("{{{name}}}",), ()),
        (("{{ name }}",), ()),
        (("{name} and {{name}}",), ("name",)),
        (("Sys {{tone}}", None, "User {{notes}} {{tone}}"), ("tone", "notes")),
        ((None,), ()),
    ],
)
def test_escaped_variable_names_follow_the_adr_310_lexer(lanes, expected) -> None:
    from tldw_chatbook.Prompt_Management.prompt_variables import escaped_variable_names

    assert escaped_variable_names(*lanes) == expected


def test_a_lane_without_double_braces_skips_the_escape_walk(monkeypatch) -> None:
    """TASK-34000.35 final review M5. The Prompts editor hint runs this per
    keystroke and the walk is pure Python per character, so a lane without
    "{{" never reaches it. RED on 38a599a314: no ``_collect_escaped_names``
    (the walk was inline, run on every lane; capability-absent)."""
    from tldw_chatbook.Prompt_Management import prompt_variables

    walked: list[str] = []
    real = prompt_variables._collect_escaped_names

    def counting(text, names):
        walked.append(text)
        return real(text, names)

    monkeypatch.setattr(prompt_variables, "_collect_escaped_names", counting)
    plain = ("Be terse.", "Summarize {notes} into Decisions } and { Actions.")
    assert prompt_variables.escaped_variable_names(*plain) == ()
    assert walked == []
    assert prompt_variables.escaped_variable_names("Be terse.", "Use {{notes}}") == ("notes",)
    assert walked == ["Use {{notes}}"]


def test_instructions_left_out_is_a_lane_flag() -> None:
    no_system = dict(apply_system=False, system_text=None, system_fingerprint=None)
    assert _application(**no_system).instructions_left_out is False  # default
    assert _application(**no_system, instructions_left_out=True).instructions_left_out is True
    with pytest.raises(TypeError):
        _application(**no_system, instructions_left_out="yes")
    with pytest.raises(ValueError):
        _application(instructions_left_out=True)  # the default _application applies System


# The dialog's floor: 55 cells of content at 64x24, at most 2 rows.
_FLOOR = dict(width=55, rows=2)


@pytest.mark.parametrize(
    ("names", "fit", "expected"),
    [
        (("notes",), _FLOOR, "{{notes}} will be inserted as {notes}"),
        (
            ("customer_account",),
            _FLOOR,
            "{{customer_account}} will be inserted as {customer_account}",
        ),
        (
            ("notes", "due_date"),
            _FLOOR,
            "{{notes}}, {{due_date}} will be inserted as {notes}, {due_date}",
        ),
        (
            ("alpha", "beta", "gamma", "delta"),
            _FLOOR,
            "{{alpha}}, {{beta}} +2 more will be inserted with single braces",
        ),
        # Too long to list in two rows: the first name and a count.
        (
            ("a" * 30, "b" * 30),
            _FLOOR,
            "{{" + "a" * 30 + "}} +1 more will be inserted with single braces",
        ),
        # A name wider than the row is never folded: count only.
        (
            ("n" * 64,),
            _FLOOR,
            "1 double-brace name will be inserted with single braces",
        ),
        (
            tuple(f"{'v' * 60}{index}" for index in range(64)),
            _FLOOR,
            "64 double-brace names will be inserted with single braces",
        ),
        (
            ("notes", "due_date"),
            dict(width=55, rows=1),
            "{{notes}} +1 more will be inserted with single braces",
        ),
        ((), _FLOOR, ""),
    ],
    ids=["one", "one-long", "two", "four", "two-wide", "one-too-wide", "64", "one-row", "none"],
)
def test_literal_brace_notice_fits_the_dialog_floor(names, fit, expected) -> None:
    """TASK-34000.35 fix round 1 (review I-1): the notice is painted whole at
    the 64x24 floor, so the copy is chosen to fit its rows."""
    from tldw_chatbook.Prompt_Management.prompt_variables import literal_brace_notice

    assert literal_brace_notice(names, **fit) == expected


def test_literal_brace_notice_detail_lists_every_name() -> None:
    from tldw_chatbook.Prompt_Management.prompt_variables import (
        literal_brace_notice_detail,
    )

    assert literal_brace_notice_detail(("a", "b", "c")) == (
        "{{a}}, {{b}}, {{c}} will be inserted as {a}, {b}, {c}"
    )
    assert literal_brace_notice_detail(()) == ""


def test_literal_brace_hint_copy() -> None:
    from tldw_chatbook.Prompt_Management.prompt_variables import literal_brace_hint

    assert literal_brace_hint(("notes", "date")) == (
        "{{notes}} is inserted as the literal text {notes}; write {notes} "
        "with single braces to be asked for a value."
    )
    assert literal_brace_hint(()) == ""


def test_prompt_insert_receipt_copy() -> None:
    from tldw_chatbook.Prompt_Management.prompt_variables import prompt_insert_receipt

    assert prompt_insert_receipt(placeholder_count=1, instructions_left_out=True) == (
        "Prompt inserted · 1 placeholder was left unfilled — it's shown in the "
        "composer · Instructions not applied"
    )
    assert prompt_insert_receipt(placeholder_count=2, instructions_left_out=False) == (
        "Prompt inserted · 2 placeholders were left unfilled — they're shown in "
        "the composer"
    )
    assert prompt_insert_receipt(placeholder_count=0, instructions_left_out=True) == (
        "Prompt inserted · Instructions not applied"
    )
    assert prompt_insert_receipt(placeholder_count=0, instructions_left_out=False) is None


def test_prompt_insert_fits_literal_is_six_lines_and_400_characters() -> None:
    from tldw_chatbook.Prompt_Management.prompt_variables import (
        PROMPT_INSERT_LITERAL_MAX_CHARS, PROMPT_INSERT_LITERAL_MAX_LINES,
        prompt_insert_fits_literal,
    )

    assert (PROMPT_INSERT_LITERAL_MAX_CHARS, PROMPT_INSERT_LITERAL_MAX_LINES) == (400, 6)
    assert prompt_insert_fits_literal("x" * 400)
    assert not prompt_insert_fits_literal("x" * 401)
    assert prompt_insert_fits_literal("\n".join(["line"] * 6))
    assert not prompt_insert_fits_literal("\n".join(["line"] * 7))
    assert prompt_insert_fits_literal("")


def test_a_single_trailing_line_break_does_not_start_a_line() -> None:
    """Fix round 1 (review M3, ruling): one final line break ends the sixth
    line; a second one, or a seventh line, is over the cap."""
    from tldw_chatbook.Prompt_Management.prompt_variables import (
        prompt_insert_fits_literal,
    )

    six = "\n".join(["line"] * 6)
    seven = "\n".join(["line"] * 7)
    assert prompt_insert_fits_literal(six + "\n")
    assert prompt_insert_fits_literal(six + "\r\n")
    assert not prompt_insert_fits_literal(six + "\n\n")
    assert not prompt_insert_fits_literal(seven)
    assert not prompt_insert_fits_literal(seven + "\n")


def test_unique_placeholder_count_ignores_the_variable_limits() -> None:
    """Fix round 1 (review M1, ruling): the receipt counts every distinct
    placeholder the composer holds; the render plan's limits do not apply."""
    from tldw_chatbook.Prompt_Management.prompt_variables import (
        unique_placeholder_count,
    )

    long_first = "{" + "n" * 65 + "} {a} {b}"
    seventy = " ".join(f"{{v{index}}}" for index in range(70))
    assert unique_placeholder_count(long_first) == 3
    assert unique_placeholder_count(seventy) == 70
    # The render plan stops at its first limit issue, which is why the
    # receipt no longer counts with it.
    assert len(compile_prompt_variables(user_text=long_first).variables) == 0
    assert len(compile_prompt_variables(user_text=seventy).variables) == 64
    assert unique_placeholder_count("{a} {b} {a}") == 2
    assert unique_placeholder_count('{"key": "value"} {{notes}} {1x} { a }') == 0
    assert unique_placeholder_count("") == 0


def test_prompt_insert_receipt_says_a_collapsed_insert_holds_them() -> None:
    """Fix round 1 (review M2, ruling): over the cap the placeholders sit in
    the collapsed token, so the receipt says so with the chip's expand key.
    It still counts and names nothing."""
    from tldw_chatbook.Prompt_Management.prompt_variables import prompt_insert_receipt

    assert prompt_insert_receipt(
        placeholder_count=1, instructions_left_out=False, expand_key="Ctrl+E"
    ) == (
        "Prompt inserted · 1 placeholder was left unfilled — it's inside the "
        "pasted text (Ctrl+E expand)"
    )
    assert prompt_insert_receipt(
        placeholder_count=2, instructions_left_out=True, expand_key="Ctrl+E"
    ) == (
        "Prompt inserted · 2 placeholders were left unfilled — they're inside "
        "the pasted text (Ctrl+E expand) · Instructions not applied"
    )
    assert prompt_insert_receipt(
        placeholder_count=0, instructions_left_out=True, expand_key="Ctrl+E"
    ) == "Prompt inserted · Instructions not applied"
    assert prompt_insert_receipt(
        placeholder_count=0, instructions_left_out=False, expand_key="Ctrl+E"
    ) is None
    with pytest.raises(TypeError):
        prompt_insert_receipt(placeholder_count=1, instructions_left_out=False, expand_key=5)
    with pytest.raises(ValueError):
        prompt_insert_receipt(placeholder_count=1, instructions_left_out=False, expand_key=" ")
