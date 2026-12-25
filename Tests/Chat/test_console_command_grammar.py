from tldw_chatbook.Chat.console_command_grammar import (
    REWIND_COMMAND_ARGUMENT_HINT,
    REWIND_COMMAND_HANDLER_ID,
    REWIND_COMMAND_NAME,
    SKILLS_COMMAND_NAME,
    CommandParse,
    ConsoleCommand,
    ConsoleCommandRegistry,
    default_console_registry,
)


def test_registered_command_parses_name_and_args():
    registry = default_console_registry()

    assert registry.parse("/prompt release note") == CommandParse(
        "command", "prompt", "release note"
    )


def test_registered_command_match_is_case_insensitive():
    registry = default_console_registry()

    assert registry.parse("/PROMPT x") == CommandParse("command", "prompt", "x")


def test_unmatched_leading_token_with_embedded_slashes_is_unknown():
    # Tokenizer rule: token = chars up to first whitespace; name = token[1:].
    # "/usr/bin/thing" has no whitespace at all, so the whole thing is one
    # token and the entire remainder (including the embedded slashes) is the
    # name — it is NOT re-split on "/".
    registry = default_console_registry()

    assert registry.parse("/usr/bin/thing") == CommandParse(
        "unknown", "usr/bin/thing", ""
    )


def test_plain_text_without_leading_slash_is_not_command():
    registry = default_console_registry()

    assert registry.parse("hello") == CommandParse("not-command")


def test_bare_system_command_has_empty_args():
    registry = default_console_registry()

    assert registry.parse("/system") == CommandParse("command", "system", "")


def test_fallback_resolver_claiming_a_word_wins_over_unknown():
    registry = default_console_registry()

    def resolver(word: str, rest: str):
        if word == "myskill":
            return CommandParse("fallback", word, rest)
        return None

    registry.register_fallback_resolver(resolver)

    assert registry.parse("/myskill do the thing") == CommandParse(
        "fallback", "myskill", "do the thing"
    )


def test_fallback_resolver_returning_none_falls_through_to_unknown():
    registry = default_console_registry()
    calls = []

    def resolver(word: str, rest: str):
        calls.append((word, rest))

    registry.register_fallback_resolver(resolver)

    assert registry.parse("/ghost text") == CommandParse("unknown", "ghost", "")
    assert calls == [("ghost", "text")]


def test_second_fallback_resolver_is_consulted_after_first_declines():
    registry = default_console_registry()
    registry.register_fallback_resolver(lambda word, rest: None)

    def second(word: str, rest: str):
        return CommandParse("fallback", word, rest) if word == "found" else None

    registry.register_fallback_resolver(second)

    assert registry.parse("/found here") == CommandParse("fallback", "found", "here")


def test_default_console_registry_registers_prompt_system_skills_prefill_and_generate_image_with_stable_ids():
    registry = default_console_registry()

    assert registry.available_names() == (
        "prompt",
        "system",
        "skills",
        "skill-cost",
        "fewer-permission-prompts",
        "reasoning-prefill",
        "prefill",
        "generate-image",
        "generate-video",
        "stream-video",
        "steer",
        "omfg",
        "rules",
        "redirect",
        "stop",
        "emergency-stop",
        "rewind",
        "research",
        "help",
        "doctor",
        "model",
        "sessions",
        "workspace",
        "new",
        "temp",
        "settings",
        "context",
        "endpoint",
        "compact",  # TASK-33621.4
        "side",
        "export",
        "goal",
        "workflow",
    )
    assert registry.parse("/reasoning-prefill") == CommandParse("command", "reasoning-prefill", "")
    assert registry.parse("/prompt") == CommandParse("command", "prompt", "")
    assert registry.parse("/system") == CommandParse("command", "system", "")
    assert registry.parse("/skills") == CommandParse("command", "skills", "")
    assert registry.parse("/skill-cost") == CommandParse("command", "skill-cost", "")
    assert registry.parse("/fewer-permission-prompts") == CommandParse(
        "command", "fewer-permission-prompts", ""
    )
    assert registry.parse("/generate-image") == CommandParse(
        "command", "generate-image", ""
    )


def test_available_names_includes_skills():
    assert SKILLS_COMMAND_NAME in default_console_registry().available_names()


def test_skills_command_parses_name_and_args():
    registry = default_console_registry()

    assert registry.parse("/skills code-review go") == CommandParse(
        "command", "skills", "code-review go"
    )


def test_fallback_resolver_can_claim_a_skill_word():
    registry = default_console_registry()

    def resolver(word: str, rest: str):
        if word == "summ":
            return CommandParse("fallback", word, rest)
        return None

    registry.register_fallback_resolver(resolver)

    assert registry.parse("/summ the doc") == CommandParse(
        "fallback", "summ", "the doc"
    )


def test_register_adds_a_new_command_available_by_name():
    registry = ConsoleCommandRegistry()
    registry.register(ConsoleCommand("foo", "[bar]", "do-foo"))

    assert registry.available_names() == ("foo",)
    assert registry.parse("/foo baz") == CommandParse("command", "foo", "baz")


def test_empty_registry_has_no_available_names_and_unknown_falls_through():
    registry = ConsoleCommandRegistry()

    assert registry.available_names() == ()
    assert registry.parse("/anything") == CommandParse("unknown", "anything", "")


def test_prefill_parses_with_args():
    registry = default_console_registry()
    assert registry.parse("/prefill pin *She pauses*") == CommandParse(
        "command", "prefill", "pin *She pauses*"
    )
    assert registry.parse("/prefill") == CommandParse("command", "prefill", "")


def test_rewind_command_constants_are_stable():
    assert REWIND_COMMAND_NAME == "rewind"
    assert REWIND_COMMAND_ARGUMENT_HINT == ""
    assert REWIND_COMMAND_HANDLER_ID == "rewind"


def test_rewind_parses_to_command_kind():
    registry = default_console_registry()
    assert registry.parse("/rewind") == CommandParse("command", "rewind", "")


def test_available_names_includes_rewind():
    assert REWIND_COMMAND_NAME in default_console_registry().available_names()
