"""``has_usable_chat_provider``: the one setup entry predicate (TASK-34100.20 AC#4).

Spec D7/§4.2: a provider is usable when its credential resolves through the
runtime's own resolver and is not a placeholder, or, for a keyless provider,
when its endpoint is the user's rather than the template's. The predicate
replaced two older ones: the boot offer's ``any_provider_configured`` (keys
only, blind to ``credential_source``) and the Summary row's
``provider_summary_configured`` (which read a bare endpoint for whichever
provider ``chat_defaults`` named once the wizard had started).

Configs here start from the shipped template (``DEFAULT_CONFIG_FROM_TOML``),
because template values are what the old predicates got wrong, and the
wizard's own saves are built with the real ``build_provider_setup_mutation``.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tldw_chatbook.Chat.provider_setup_persistence import (
    ProviderSetupDraft,
    ProviderSetupMutation,
    build_provider_setup_mutation,
)
from tldw_chatbook.config import DEFAULT_CONFIG_FROM_TOML
from tldw_chatbook.provider_registry import (
    KEYLESS_PROVIDER_KEYS,
    PROVIDERS_REQUIRING_API_KEY_KEYS,
)
from tldw_chatbook.UI.Wizards.first_run_setup_state import (
    ROW_ATTENTION,
    ROW_CONFIGURED,
    ROW_DEFAULT,
    build_summary_rows,
    env_keys_that_silenced_first_run,
    setup_recovery_action,
    should_offer_wizard,
)

#: The template's own llama.cpp endpoint (default_config.toml).
TEMPLATE_LLAMA_URL = "http://localhost:8080"
USER_LLAMA_URL = "http://127.0.0.1:8194"


def _template() -> dict:
    return deepcopy(DEFAULT_CONFIG_FROM_TOML)


def _usable(config: Mapping, environ: Mapping[str, str]) -> bool:
    from tldw_chatbook.Setup.entry import has_usable_chat_provider

    return has_usable_chat_provider(config, environ)


def _apply(config: dict, mutation: ProviderSetupMutation) -> dict:
    """Apply a provider-setup mutation to a config dict, as the writer would."""
    for dotted, values in mutation.section_values.items():
        table = config
        for part in dotted.split("."):
            table = table.setdefault(part, {})
        table.update(values)
    for dotted, keys in mutation.delete_keys.items():
        table = config
        for part in dotted.split("."):
            table = table.get(part, {})
        for key in keys:
            table.pop(key, None)
    return config


def _llama_save(config: dict, *, endpoint: str, model: str) -> dict:
    """The wizard's keyless llama.cpp save ("Use this server"), Model step or skip."""
    draft = ProviderSetupDraft(
        provider="llama_cpp",
        model=model,
        endpoint=endpoint,
        credential_source="none",
        credential_revision=0,
        draft_generation=0,
    )
    mutation = build_provider_setup_mutation(
        draft, config, credential_only=not model
    )
    return _apply(config, mutation)


def _rows(config: Mapping, environ: Mapping[str, str]) -> dict:
    rows = build_summary_rows(config, environ, rag_deps_installed=False)
    return {row.label: row for row in rows}


def _provider_row(config: Mapping, environ: Mapping[str, str]):
    return _rows(config, environ)["Provider"]


# --- AC#8: the three cases that keep today's answer ---------------------------


class TestCasesThatKeepTodaysAnswer:
    def test_the_shipped_template_alone_offers_setup(self):
        config = _template()

        assert _usable(config, {}) is False
        assert should_offer_wizard(config, {}) is True
        assert setup_recovery_action(config, {}) == "offer"

    def test_an_exported_key_skips_the_offer_and_names_the_variable(self):
        config = _template()
        environ = {"OPENAI_API_KEY": "sk-g08-exported-test-key"}

        assert config["api_settings"]["openai"]["api_key_env_var"] == "OPENAI_API_KEY"
        assert should_offer_wizard(config, environ) is False
        assert env_keys_that_silenced_first_run(config, environ) == ("OPENAI_API_KEY",)

    def test_use_this_server_at_the_template_endpoint_reads_ticked(self):
        """F2: the one-click llama.cpp save at the template's own address."""
        config = _llama_save(_template(), endpoint=TEMPLATE_LLAMA_URL, model="qwen2.5")
        config["first_run"] = {"setup_started": True}

        assert config["api_settings"]["llama_cpp"]["api_url"] == TEMPLATE_LLAMA_URL
        assert _usable(config, {}) is True
        row = _provider_row(config, {})
        assert row.ok is True
        assert row.detail == "llama_cpp"

    def test_use_this_server_then_skip_model_still_reads_ticked(self):
        """c394a7c584: a Model skip saves the connection and no [chat_defaults].

        The kept answer is the one on screen, painted by the model-skip
        overlay (``first_run_model_skip.rows_after_skip``) in the run that
        skipped: "✓ Provider — llama.cpp (connection saved)". The raw rows
        under it ask about chat_defaults' provider, the template's keyless
        OpenAI, and read ✗ and – exactly as on dev (review r2, g08-r2-01).
        """
        from tldw_chatbook.UI.Wizards.first_run_model_skip import rows_after_skip
        from tldw_chatbook.UI.Wizards.first_run_setup_state import (
            build_first_run_summary_actions,
        )

        config = _llama_save(_template(), endpoint=TEMPLATE_LLAMA_URL, model="")
        config["first_run"] = {"setup_started": True}

        assert config["chat_defaults"]["provider"] == "OpenAI"  # untouched
        assert config["provider_setup"]["confirmed"] == {"llama_cpp": True}
        assert _usable(config, {}) is True  # the boot offer's answer
        raw = _rows(config, {})
        assert (raw["Provider"].state, raw["Provider"].detail) == (
            ROW_ATTENTION,
            "no credentials or saved endpoint",
        )
        assert (raw["Default model"].state, raw["Default model"].detail) == (
            ROW_DEFAULT,
            "not selected",
        )
        assert build_first_run_summary_actions(
            provider_configured=raw["Provider"].ok,
            model_configured=raw["Default model"].ok,
        )[0] == "review_provider"

        painted, named = rows_after_skip(
            tuple(raw.values()),
            "llama_cpp",
            {label: row.state for label, row in raw.items()},
            config,
        )
        shown = {row.label: row for row in painted}
        assert (shown["Provider"].state, shown["Provider"].detail) == (
            ROW_CONFIGURED,
            "llama.cpp (connection saved)",
        )
        assert shown["Default model"].state == ROW_ATTENTION
        assert named == "llama_cpp"


# --- template values never count ---------------------------------------------


class TestTemplateValuesNeverCount:
    def test_the_template_llama_endpoint_without_a_save_never_skips_the_offer(self):
        """The any-provider question never counts the template's address. The
        Summary's one-provider question gives Console readiness's verdict
        instead (code review item 1b), which counts it, as dev's Summary did
        once setup had started."""
        config = _template()
        config["chat_defaults"] = {"provider": "llama_cpp", "model": ""}

        assert _usable(config, {}) is False
        assert should_offer_wizard(config, {}) is True
        config["first_run"] = {"setup_started": True}
        assert _provider_row(config, {}).ok is True

    def test_a_keyed_providers_template_endpoint_is_not_a_provider(self):
        """Hugging Face ships an api_base_url; with no key it cannot chat."""
        config = _template()
        config["first_run"] = {"setup_started": True}
        config["chat_defaults"] = {"provider": "huggingface", "model": ""}

        assert config["api_settings"]["huggingface"]["api_base_url"]
        assert _provider_row(config, {}).ok is False

    def test_the_template_placeholder_key_does_not_count(self):
        config = _template()

        assert config["api_settings"]["google"]["api_key"] == "<API_KEY_HERE>"
        assert _usable(config, {}) is False

    def test_a_confirmed_template_sample_still_holding_its_values_does_not_count(self):
        """Owner ruling 2026-11-05, "Values decide": a sample is not the user's."""
        config = _template()
        assert config["api_settings"]["vllm"]["template_sample"] is True
        config["provider_setup"] = {"confirmed": {"vllm": True}}

        assert _usable(config, {}) is False

    def test_a_template_sample_pointed_at_the_users_server_counts(self):
        config = _template()
        config["api_settings"]["vllm"]["api_url"] = "http://127.0.0.1:8195/v1/chat/completions"
        config["provider_setup"] = {"confirmed": {"vllm": True}}

        assert _usable(config, {}) is True


# --- credentials resolve through the runtime's resolver ------------------------


class TestCredentialsResolveLikeTheRuntime:
    def test_a_stored_key_counts(self):
        config = _template()
        config["api_settings"]["anthropic"]["api_key"] = "sk-ant-g08-stored"

        assert _usable(config, {}) is True

    def test_ciphertext_is_not_a_credential(self):
        config = _template()
        config["api_settings"]["anthropic"]["api_key"] = "enc:not-decrypted"

        assert _usable(config, {}) is False

    def test_stored_source_ignores_an_exported_variable(self):
        config = _template()
        config["api_settings"]["openai"]["credential_source"] = "stored"

        assert _usable(config, {"OPENAI_API_KEY": "sk-g08-env"}) is False

    def test_environment_source_ignores_a_stored_key(self):
        """Delta 2 (code review item 3): the offer and the notice follow the
        variable, not the leftover stored key. Dev skipped the offer on any
        stored key and showed no notice beside one."""
        config = _template()
        config["api_settings"]["openai"]["credential_source"] = "environment"
        config["api_settings"]["openai"]["api_key"] = "sk-g08-stored"
        environ = {"OPENAI_API_KEY": "sk-g08-env"}

        # Only the stored key, which this source never sends: setup is offered.
        assert should_offer_wizard(config, {}) is True
        assert env_keys_that_silenced_first_run(config, {}) == ()
        # The variable exported beside it: no offer, and the notice names it.
        assert should_offer_wizard(config, environ) is False
        assert env_keys_that_silenced_first_run(config, environ) == ("OPENAI_API_KEY",)

        assert _usable(config, {}) is False
        assert _usable(config, environ) is True

    def test_the_default_variable_name_counts_without_api_key_env_var(self):
        config = _template()
        del config["api_settings"]["openai"]["api_key_env_var"]

        assert _usable(config, {"OPENAI_API_KEY": "sk-g08-env"}) is True
        assert env_keys_that_silenced_first_run(
            config, {"OPENAI_API_KEY": "sk-g08-env"}
        ) == ("OPENAI_API_KEY",)


# --- behaviour deltas (listed in TASK-34100.20's notes) ------------------------


class TestBehaviourDeltas:
    def test_a_users_keyless_endpoint_alone_is_not_offered_setup(self):
        """Owner question 1, default (a): spec D7/§4.2 read as "usable provider,
        no first-run offer". The old gate offered once (its docstring called
        that an accepted limitation)."""
        config = _llama_save(_template(), endpoint=USER_LLAMA_URL, model="qwen2.5")
        config.pop("first_run", None)

        assert _usable(config, {}) is True
        assert should_offer_wizard(config, {}) is False
        assert setup_recovery_action(config, {}) == "none"

    def test_a_hand_edited_keyless_endpoint_without_provenance_is_offered_setup(self):
        """Review r2 (g08-r2-02): only ``[provider_setup] confirmed.<key>``
        makes a keyless endpoint the user's. A config with no such record (one
        written before the table existed, or edited by hand) is offered setup
        once, exactly as on dev."""
        config = _template()
        config["api_settings"]["llama_cpp"]["api_url"] = USER_LLAMA_URL

        assert "provider_setup" not in config
        assert _usable(config, {}) is False
        assert should_offer_wizard(config, {}) is True

    def test_credential_source_none_with_a_key_left_in_the_table_offers_setup(self):
        config = _template()
        config["api_settings"]["openai"]["api_key"] = "sk-g08-left-behind"
        config["api_settings"]["openai"]["credential_source"] = "none"

        assert _usable(config, {}) is False
        assert should_offer_wizard(config, {}) is True

    def test_stored_source_with_only_an_exported_key_offers_setup(self):
        config = _template()
        config["api_settings"]["openai"]["credential_source"] = "stored"

        assert should_offer_wizard(config, {"OPENAI_API_KEY": "sk-g08-env"}) is True

    def test_another_providers_saved_server_never_ticks_the_defaults_row(self):
        """Review r2 (g08-r2-01): the rows ask about chat_defaults' provider.

        A saved llama.cpp server makes llama.cpp usable, not the keyless
        Anthropic default the rows are labelled with, so the Provider row is
        ✗ and Default model –, never "✓ Provider — anthropic".
        """
        config = _llama_save(_template(), endpoint=USER_LLAMA_URL, model="")
        config["first_run"] = {"setup_started": True}
        config["chat_defaults"] = {"provider": "anthropic", "model": "claude-x"}

        assert _usable(config, {}) is True  # the boot offer's answer
        rows = _rows(config, {})
        assert (rows["Provider"].state, rows["Provider"].detail) == (
            ROW_ATTENTION,
            "no credentials or saved endpoint",
        )
        assert rows["Default model"].ok is False

    def test_another_providers_key_never_ticks_the_defaults_row(self):
        """A stored Anthropic key beside the template's keyless OpenAI default.

        Dev's row ticked here ("✓ Provider — OpenAI", and "✓ Default model —
        gpt-5.6-terra" with Start chatting), the same mismatch with a key;
        the default's provider decides now.
        """
        config = _template()
        config["first_run"] = {"setup_started": True}
        config["api_settings"]["anthropic"]["api_key"] = "sk-ant-g08-stored"

        rows = _rows(config, {})
        assert rows["Provider"].ok is False
        assert (rows["Default model"].state, rows["Default model"].detail) == (
            ROW_DEFAULT,
            "not selected",
        )

    @pytest.mark.parametrize("provider", ["local_mlx_lm", "local_llm"])
    def test_a_real_save_dev_misread_now_ticks_the_summary(self, provider):
        """Code review item 2 (a favourable delta, delta 4). Dev's row read an
        ``api_url``/``api_base_url`` from the table named exactly like
        chat_defaults' provider. MLX-LM saves a host and port instead
        (TASK-41145), and local_llm's table is ``[api_settings.local-llm]``,
        so dev read ✗ right after the wizard's own save; the predicate reads
        the save's provenance record and ticks."""
        config = _template()
        draft = ProviderSetupDraft(
            provider=provider,
            model="m1",
            endpoint=USER_LLAMA_URL,
            credential_source="none",
            credential_revision=0,
            draft_generation=0,
        )
        config = _apply(config, build_provider_setup_mutation(draft, config))
        config["first_run"] = {"setup_started": True}

        assert config["chat_defaults"]["provider"] == provider
        assert config["provider_setup"]["confirmed"] == {provider: True}
        rows = _rows(config, {})
        assert (rows["Provider"].state, rows["Provider"].detail) == (
            ROW_CONFIGURED,
            provider,
        )
        assert (rows["Default model"].state, rows["Default model"].detail) == (
            ROW_CONFIGURED,
            "m1",
        )

    def test_the_defaults_own_provider_ticks_both_rows(self):
        config = _template()
        config["first_run"] = {"setup_started": True}
        config["api_settings"]["openai"]["api_key"] = "sk-g08-stored"

        rows = _rows(config, {})
        assert (rows["Provider"].state, rows["Provider"].detail) == (
            ROW_CONFIGURED,
            "OpenAI",
        )
        assert (rows["Default model"].state, rows["Default model"].detail) == (
            ROW_CONFIGURED,
            "gpt-5.6-terra",
        )

    def test_the_predicate_asked_about_one_provider_reads_only_its_table(self):
        from tldw_chatbook.Setup.entry import has_usable_chat_provider

        config = _llama_save(_template(), endpoint=USER_LLAMA_URL, model="")
        environ = {"ANTHROPIC_API_KEY": "sk-ant-g08-env"}

        assert has_usable_chat_provider(config, environ) is True
        # chat_defaults spells providers either way ("OpenAI", "llama_cpp").
        assert has_usable_chat_provider(config, environ, provider="llama_cpp") is True
        assert has_usable_chat_provider(config, environ, provider="Anthropic") is True
        assert has_usable_chat_provider(config, environ, provider="OpenAI") is False
        assert has_usable_chat_provider(config, environ, provider="") is False
        assert has_usable_chat_provider(config, environ, provider="nonesuch") is False

    @pytest.mark.parametrize(
        ("edit", "provider"),
        [
            ("model_at_template_endpoint", "ollama"),
            ("chat_defaults_names_it", "llama_cpp"),
            ("older_template_endpoint", "llama_cpp"),
        ],
    )
    def test_a_keyless_edit_with_no_setup_record_is_offered_setup_as_on_dev(
        self, edit, provider
    ):
        """Delta 5 (review r2, g08-r2-02/g08vr2-02): with no [provider_setup]
        table, dev's legacy fallback in ``provider_setup_is_explicitly_configured``
        counts any owned value differing from today's template. That counted an
        older template's own example address (llama.cpp's pre-2026-07-23
        ``/completion`` URL, 8180a63dd5, which no migration rewrites) as "a
        local server you set up", against AC#4. The predicate no longer
        consults that fallback: a model edit at the template endpoint,
        chat_defaults naming the provider, and the old address are offered
        setup once and get dev's env-key notice, as on dev."""
        config = _template()
        config.pop("first_run", None)
        if edit == "model_at_template_endpoint":
            config["api_settings"]["ollama"]["model"] = "llama3"
        elif edit == "chat_defaults_names_it":
            config["chat_defaults"] = {"provider": "llama_cpp", "model": "qwen2.5"}
        else:
            config["api_settings"]["llama_cpp"]["api_url"] = (
                "http://localhost:8080/completion"
            )
        environ = {"OPENAI_API_KEY": "sk-g08-env"}

        assert "provider_setup" not in config
        assert _usable(config, {}) is False
        assert should_offer_wizard(config, {}) is True
        assert env_keys_that_silenced_first_run(config, environ) == ("OPENAI_API_KEY",)

        # Only an explicit record counts: the save that writes it (setup,
        # Settings, Console's Get started) makes the same table the user's.
        config["provider_setup"] = {"confirmed": {provider: True}}
        assert _usable(config, {}) is True
        assert should_offer_wizard(config, {}) is False


# --- a legacy keyless default: the offer is conservative, the Summary mirrors --
# --- Console readiness (code review, item 1) -----------------------------------


def _legacy_keyless_default() -> dict:
    """chat_defaults names llama.cpp at the user's own address, saved before
    ``[provider_setup]`` existed (or edited by hand): no provenance record."""
    config = _template()
    config.pop("first_run", None)
    config["api_settings"]["llama_cpp"]["api_url"] = USER_LLAMA_URL
    config["chat_defaults"]["provider"] = "llama_cpp"
    config["chat_defaults"]["model"] = "qwen2.5-0.5b-instruct"
    assert "provider_setup" not in config
    return config


class TestLegacyKeylessDefault:
    def test_the_summary_ticks_it_as_dev_and_console_readiness_do(self):
        """Code review item 1 (Important): with Provider skipped, no overlay
        applies, so the raw rows show. Dev read "✓ Provider — llama_cpp",
        "✓ Default model — qwen2.5-0.5b-instruct" and Start chatting, and
        Console readiness is Ready; the round-r2 head read ✗, – and Review
        provider setup."""
        from tldw_chatbook.Chat.provider_readiness import get_provider_readiness
        from tldw_chatbook.UI.Wizards.first_run_setup_state import (
            build_first_run_summary_actions,
        )

        config = _legacy_keyless_default()
        config["first_run"] = {"setup_started": True}

        assert get_provider_readiness("llama_cpp", config, environ={}).ready is True
        rows = _rows(config, {})
        assert (rows["Provider"].state, rows["Provider"].detail) == (
            ROW_CONFIGURED,
            "llama_cpp",
        )
        assert (rows["Default model"].state, rows["Default model"].detail) == (
            ROW_CONFIGURED,
            "qwen2.5-0.5b-instruct",
        )
        assert build_first_run_summary_actions(
            provider_configured=rows["Provider"].ok,
            model_configured=rows["Default model"].ok,
        )[0] == "start_chatting"

    def test_a_setup_table_from_another_providers_save_still_ticks_it(self):
        """Code review item 1b: the residual after item 1. Once another
        provider's save has written ``[provider_setup]`` (here Ollama, saved
        with Model skipped, which keeps chat_defaults), the llama.cpp default
        has no ``confirmed`` record of its own. Dev read ✓, ✓ and Start
        chatting and readiness is Ready; b5d17437a3 read ✗ there."""
        from tldw_chatbook.Chat.provider_readiness import get_provider_readiness
        from tldw_chatbook.UI.Wizards.first_run_setup_state import (
            build_first_run_summary_actions,
        )

        config = _legacy_keyless_default()
        draft = ProviderSetupDraft(
            provider="ollama",
            model="",
            endpoint="http://127.0.0.1:11999/v1/chat/completions",
            credential_source="none",
            credential_revision=0,
            draft_generation=0,
        )
        config = _apply(
            config, build_provider_setup_mutation(draft, config, credential_only=True)
        )
        config["first_run"] = {"setup_started": True}

        assert config["provider_setup"]["confirmed"] == {"ollama": True}
        assert config["chat_defaults"]["provider"] == "llama_cpp"  # the skip kept it
        assert get_provider_readiness("llama_cpp", config, environ={}).ready is True
        rows = _rows(config, {})
        assert (rows["Provider"].state, rows["Provider"].detail) == (
            ROW_CONFIGURED,
            "llama_cpp",
        )
        assert (rows["Default model"].state, rows["Default model"].detail) == (
            ROW_CONFIGURED,
            "qwen2.5-0.5b-instruct",
        )
        assert build_first_run_summary_actions(
            provider_configured=rows["Provider"].ok,
            model_configured=rows["Default model"].ok,
        )[0] == "start_chatting"
        # The boot offer's any-provider answer stays confirmed-only: the
        # Ollama record counts, the llama.cpp default does not.
        assert _usable(config, {}) is True

    def test_only_the_provider_the_rows_name_is_asked(self):
        """The keyless llama.cpp server never ticks a keyed default."""
        config = _legacy_keyless_default()
        config["first_run"] = {"setup_started": True}
        config["chat_defaults"]["provider"] = "OpenAI"  # the template's, keyless

        assert _provider_row(config, {}).ok is False

    def test_the_same_profile_is_still_offered_setup_at_boot(self):
        """The any-provider question stays confirmed-only (finisher item 2):
        offered once, with dev's env-key notice, as on dev."""
        config = _legacy_keyless_default()
        environ = {"OPENAI_API_KEY": "sk-g08-env"}

        assert _usable(config, {}) is False
        assert should_offer_wizard(config, {}) is True
        assert setup_recovery_action(config, {}) == "offer"
        assert env_keys_that_silenced_first_run(config, environ) == ("OPENAI_API_KEY",)


# --- the env-key notice follows the same gate ----------------------------------


class TestEnvKeyNoticeFollowsTheGate:
    def test_a_saved_keyless_server_silences_the_notice(self):
        config = _llama_save(_template(), endpoint=USER_LLAMA_URL, model="qwen2.5")
        config.pop("first_run", None)

        assert env_keys_that_silenced_first_run(
            config, {"OPENAI_API_KEY": "sk-g08-env"}
        ) == ()

    def test_a_stored_key_silences_the_notice(self):
        config = _template()
        config["api_settings"]["anthropic"]["api_key"] = "sk-ant-g08-stored"

        assert env_keys_that_silenced_first_run(
            config, {"OPENAI_API_KEY": "sk-g08-env"}
        ) == ()

    def test_a_variable_the_provider_does_not_read_is_not_named(self):
        config = _template()
        config["api_settings"]["openai"]["credential_source"] = "stored"

        assert env_keys_that_silenced_first_run(
            config, {"OPENAI_API_KEY": "sk-g08-env"}
        ) == ()

    def test_several_exported_keys_are_named_once_in_config_order(self):
        config = _template()
        environ = {
            "ANTHROPIC_API_KEY": "sk-ant-g08-env",
            "OPENAI_API_KEY": "sk-g08-env",
        }

        assert env_keys_that_silenced_first_run(config, environ) == (
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
        )


# --- generated configs ---------------------------------------------------------

_TEMPLATE_TABLES = tuple(sorted(DEFAULT_CONFIG_FROM_TOML["api_settings"]))
_OTHER_SECTIONS = tuple(
    sorted(name for name in DEFAULT_CONFIG_FROM_TOML if name != "api_settings")
)


def _provider_key(table: str) -> str:
    from tldw_chatbook.Chat.provider_readiness import provider_config_key

    return provider_config_key(table)


_KEYED_TABLES = tuple(
    table for table in _TEMPLATE_TABLES if _provider_key(table) in PROVIDERS_REQUIRING_API_KEY_KEYS
)
#: MLX-LM saves a host and port, not an endpoint URL; every other keyless table.
_KEYLESS_URL_TABLES = tuple(
    table
    for table in _TEMPLATE_TABLES
    if _provider_key(table) in KEYLESS_PROVIDER_KEYS
    and _provider_key(table) != "local_mlx_lm"
)


@st.composite
def _template_configs(draw):
    config = {
        name: deepcopy(DEFAULT_CONFIG_FROM_TOML[name])
        for name in draw(st.sets(st.sampled_from(_OTHER_SECTIONS)))
    }
    tables = draw(st.sets(st.sampled_from(_TEMPLATE_TABLES)))
    config["api_settings"] = {
        table: deepcopy(DEFAULT_CONFIG_FROM_TOML["api_settings"][table])
        for table in sorted(tables)
    }
    return config


@pytest.mark.property
@settings(
    max_examples=60,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)
@given(
    config=_template_configs(),
    addition=st.sampled_from(("neither", "key", "endpoint", "model")),
    keyed=st.sampled_from(_KEYED_TABLES),
    keyless=st.sampled_from(_KEYLESS_URL_TABLES),
    confirmed=st.booleans(),
    port=st.integers(min_value=20000, max_value=29999),
)
def test_generated_template_configs_count_only_a_real_key_or_a_users_endpoint(
    config, addition, keyed, keyless, confirmed, port
):
    if addition == "key":
        table = config["api_settings"].setdefault(
            keyed, deepcopy(DEFAULT_CONFIG_FROM_TOML["api_settings"][keyed])
        )
        table["api_key"] = f"sk-g08-generated-{port}"
    elif addition == "endpoint":
        table = config["api_settings"].setdefault(
            keyless, deepcopy(DEFAULT_CONFIG_FROM_TOML["api_settings"][keyless])
        )
        field_name = "api_base_url" if "api_base_url" in table else "api_url"
        table[field_name] = f"http://127.0.0.1:{port}/v1"
        if confirmed:
            config["provider_setup"] = {"confirmed": {_provider_key(keyless): True}}
    elif addition == "model":
        # Delta 5 (review r2): a model typed at the template endpoint never
        # counts, with or without a [provider_setup] table that confirms
        # nothing; dev's legacy value-vs-template fallback is not consulted.
        table = config["api_settings"].setdefault(
            keyless, deepcopy(DEFAULT_CONFIG_FROM_TOML["api_settings"][keyless])
        )
        table["model"] = f"user-model-{port}"
        if confirmed:
            config["provider_setup"] = {"confirmed": {}}

    # A keyless endpoint counts only through an explicit confirmed.<key>.
    usable = addition == "key" or (addition == "endpoint" and confirmed)
    assert _usable(config, {}) is usable
    assert should_offer_wizard(config, {}) is (not usable)


# --- the Summary's keyless answer is Console readiness's verdict ---------------
# --- (code review, item 1b) ----------------------------------------------------

_KEYLESS_TEMPLATE_TABLES = tuple(
    table for table in _TEMPLATE_TABLES if _provider_key(table) in KEYLESS_PROVIDER_KEYS
)


@pytest.mark.parametrize(
    "shape", ["no_setup_table", "table_without_it", "confirmed", "template_sample"]
)
@pytest.mark.parametrize("table", _KEYLESS_TEMPLATE_TABLES)
def test_the_summary_gives_readiness_verdict_for_every_keyless_provider(table, shape):
    """Asked about one keyless provider (the Summary's rows), the predicate's
    answer is the verdict Console readiness gives for it, whatever the
    provenance record says, so the two cannot drift. The any-provider question
    (the boot offer) stays confirmed-only and is pinned above."""
    from tldw_chatbook.Chat.provider_readiness import get_provider_readiness
    from tldw_chatbook.Setup.entry import has_usable_chat_provider

    config = _template()
    config["first_run"] = {"setup_started": True}
    config["chat_defaults"] = {"provider": table, "model": "m1"}
    key = _provider_key(table)
    if shape == "table_without_it":
        config["provider_setup"] = {"confirmed": {"openai": True}}
    elif shape == "confirmed":
        config["provider_setup"] = {"confirmed": {key: True}}
    elif shape == "template_sample":
        config["api_settings"][table]["template_sample"] = True
        config["provider_setup"] = {"confirmed": {key: True}}

    verdict = get_provider_readiness(table, config, environ={}).ready
    assert has_usable_chat_provider(config, {}, provider=table) is verdict
    assert _provider_row(config, {}).ok is verdict
