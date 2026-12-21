"""TASK-33005.3: one readiness vocabulary for every model surface (spec §5).

'Ready · not tested', 'Ready · reachable HH:MM', 'Ready · verified HH:MM' or
'Not ready · <reason>' -- one mapping owns the words, and a key accepted by a
model listing is recorded apart from a successful paid generation.
"""

from __future__ import annotations

import re
from dataclasses import replace
from datetime import datetime
from typing import get_args

import pytest

import tldw_chatbook.Chat.provider_test_evidence as evidence_module
from tldw_chatbook.Chat import console_session_settings as session_settings
from tldw_chatbook.Chat.console_session_settings import (
    ConsoleSessionSettings,
    ConsoleSettingsBlockerCode,
    ConsoleSettingsReadiness,
    build_console_settings_readiness,
    model_readiness_words,
    readiness_words,
    verdict_readiness_words,
)
from tldw_chatbook.Provider_Contract.provider_endpoint_contract import (
    canonical_connection_identity,
)
from tldw_chatbook.Chat.provider_test_evidence import (
    EndpointFailureCategory,
    ProviderConnectionEvidence,
    ProviderDraftIdentity,
    ProviderGenerationProbeResult,
    ProviderProbeResult,
    ProviderReadinessSnapshot,
    ProviderTestEvidence,
    ProviderTestEvidenceStore,
    ReadinessVerdictCode,
    connection_credential_revision,
    provider_connection_evidence,
)

WORD = re.compile(
    r"Ready · not tested"
    r"|Ready · (reachable|verified) \d\d:\d\d"
    r"|Ready · reachable \d\d:\d\d · model not listed"  # TASK-47879
    r"|Key verified \d\d:\d\d"
    r"|Not ready · [a-z][a-zA-Z :0-9]*"
)
#: An aware LOCAL time, so the expected HH:MM never depends on the machine's zone.
SEEN = datetime(2026, 10, 1, 9, 7).astimezone()
OPENAI_KEY = "sk-test-openai-readiness-words"
OPENAI_CONFIG = {"api_settings": {"openai": {"api_key": OPENAI_KEY}}}
LLAMA_CONFIG = {"api_settings": {"llama_cpp": {"api_url": "http://127.0.0.1:9099"}}}


def _identity(provider: str, endpoint: str, key: str | None = None):
    return ProviderDraftIdentity(
        provider_key=provider,
        connection_identity=canonical_connection_identity(provider, endpoint),
        credential_source="stored" if key else "none",
        credential_revision=connection_credential_revision(key),
        draft_generation=0,
    )


LLAMA = _identity("llama_cpp", "http://127.0.0.1:9099")
OPENAI = _identity("openai", "https://api.openai.com/v1", OPENAI_KEY)


def _console(
    provider: str, config, evidence: ProviderTestEvidence
) -> ConsoleSettingsReadiness:
    owner = ProviderConnectionEvidence()
    owner.publish(evidence, order=1)
    readiness = build_console_settings_readiness(
        ConsoleSessionSettings(provider=provider, model="model-a"),
        app_config=config,
        environ={},
        connection_evidence=owner,
    )
    assert readiness.connection == evidence.identity  # The build HIT the record.
    return readiness


def test_every_blocker_failure_and_verdict_code_reads_as_exactly_one_word():
    """AC#7: one mapping owns the words; a new code without one fails here."""
    reasons = session_settings._NOT_READY_REASONS
    failures = session_settings._FAILURE_REASONS
    verdicts = session_settings._VERDICT_READINESS

    assert set(reasons) == set(get_args(ConsoleSettingsBlockerCode))
    assert set(failures) == set(get_args(EndpointFailureCategory))
    assert set(verdicts) == set(get_args(ReadinessVerdictCode))
    for reason in (*reasons.values(), *failures.values()):
        assert WORD.fullmatch(f"Not ready · {reason}"), reason
    for code, reads in verdicts.items():
        assert reads in {"evidence", None} or reads in reasons, code
    # Longest reason (with a 5-digit port) fits the switcher's 28-cell column.
    assert max(len(f"Not ready · {r}") for r in reasons.values()) <= 28
    assert len("Not ready · refused :65535") <= 28


def test_config_only_readiness_reads_not_tested_or_a_blocker():
    ready = ConsoleSettingsReadiness("Ready", "Ready.", True)
    no_key = ConsoleSettingsReadiness(
        "Not ready",
        "API key missing",
        False,
        operability="not_ready",
        blocker="credential_missing",
        recovery_action="configure_credential",
        configuration="incomplete",
        configuration_issue="credential_missing",
        credential="missing",
    )

    assert readiness_words(ready) == "Ready · not tested"
    assert readiness_words(no_key) == "Not ready · no key"
    # Facets without an observed connection prove nothing (P4's pin, kept).
    assert readiness_words(replace(ready, endpoint="reachable")) == (
        "Ready · not tested"
    )


@pytest.mark.parametrize(
    ("category", "word"),
    [
        ("connection_refused", "Not ready · refused :9099"),
        ("timeout", "Not ready · timed out"),
        ("unauthorized", "Not ready · key rejected"),
        ("forbidden", "Not ready · key rejected"),
    ],
)
def test_a_known_failure_names_its_reason_and_only_the_port(category, word):
    readiness = _console(
        "llama_cpp",
        LLAMA_CONFIG,
        ProviderTestEvidence(LLAMA, "unreachable", (), category, observed_at=SEEN),
    )

    assert readiness_words(readiness) == word
    assert "127.0.0.1" not in word


def test_a_local_endpoint_that_listed_models_reads_reachable_at_the_observed_time():
    """AC#3/#9: local endpoint, its listing answered, at the local time seen."""
    readiness = _console(
        "llama_cpp",
        LLAMA_CONFIG,
        ProviderTestEvidence(LLAMA, "reachable", ("model-a",), observed_at=SEEN),
    )

    assert readiness_words(readiness) == "Ready · reachable 09:07"


@pytest.mark.parametrize(
    ("listed", "word"),
    [
        (("model-a", "model-b"), "Ready · reachable 09:07"),
        (("other-model",), "Ready · reachable 09:07 · model not listed"),
        # A listing that names nothing, or one cut at its cap, proves nothing.
        ((), "Ready · reachable 09:07"),
        (tuple(f"m-{index}" for index in range(100)), "Ready · reachable 09:07"),
    ],
    ids=["listed", "unlisted", "names-nothing", "capped"],
)
def test_a_local_server_listing_other_models_says_so_without_blocking(listed, word):
    """TASK-47879: a server whose listing named other models read 'Ready ·
    reachable', as if the chat's model were there. The word now says the
    model is not listed, and never blocks: llama.cpp answers whatever name
    it is sent, so its chat still sends."""
    readiness = _console(
        "llama_cpp",
        LLAMA_CONFIG,
        ProviderTestEvidence(LLAMA, "reachable", listed, observed_at=SEEN),
    )

    assert readiness_words(readiness) == word
    assert WORD.fullmatch(word)
    assert readiness.operability == "ready_to_send"
    assert readiness.native_send_supported
    # Switch model words each row for its own model.
    assert model_readiness_words(readiness, "model-a") == word
    if listed:
        assert model_readiness_words(readiness, listed[0]) == (
            "Ready · reachable 09:07"
        )


_LISTED = ("Ready · reachable 09:07", "Model · Confirmed")
_NOT_LISTED = (
    "Ready · reachable 09:07 · model not listed",
    "Model · Selected — not in this server's model list",
)


@pytest.mark.parametrize(
    ("provider", "endpoint", "model", "expected"),
    [
        ("ollama", "http://127.0.0.1:11434", "llama3.2", _LISTED),
        # Review r2: any provider; Custom OpenAI on Ollama's /v1 lists the tag.
        ("custom", "http://127.0.0.1:11434/v1", "llama3.2", _LISTED),
        # A tagged id stays exact: llama3.2:1b is not llama3.2:latest.
        ("ollama", "http://127.0.0.1:11434", "llama3.2:1b", _NOT_LISTED),
    ],
    ids=["ollama-latest-tag", "custom-endpoint-latest-tag", "tagged-id-exact"],
)
def test_an_untagged_model_is_listed_under_its_latest_tag(
    provider, endpoint, model, expected
):
    """TASK-47879 review r1/r2: first-run saves ``llama3.2`` and Ollama's
    listing names ``llama3.2:latest``. Readiness read 'model not listed' and
    Chat settings 'not in this server's model list', though sends work: an
    untagged id is its ``:latest`` tag, whichever provider reached the
    server."""
    word, row = expected
    from tldw_chatbook.Widgets.Console.console_settings_summary import (
        build_console_readiness_presentation,
    )

    identity = _identity(provider, endpoint)
    owner = ProviderConnectionEvidence()
    owner.publish(
        ProviderTestEvidence(
            identity, "reachable", ("llama3.2:latest", "qwen3:4b"), observed_at=SEEN
        ),
        order=1,
    )
    readiness = build_console_settings_readiness(
        ConsoleSessionSettings(provider=provider, model=model),
        app_config={"api_settings": {provider: {"api_url": endpoint}}},
        environ={},
        connection_evidence=owner,
    )

    assert readiness.connection == identity  # The build HIT the record.
    assert readiness_words(readiness) == word
    assert model_readiness_words(readiness, model) == word
    assert build_console_readiness_presentation(readiness).model_row == row


def test_a_cloud_key_accepted_by_its_listing_reads_verified():
    """AC#2/#6: an authenticated listing verifies the key, not generation."""
    readiness = _console(
        "openai",
        OPENAI_CONFIG,
        ProviderTestEvidence(
            OPENAI,
            "reachable",
            ("model-a",),
            credential="listing_accepted",
            observed_at=SEEN,
        ),
    )

    assert readiness.credential == "listing_accepted"
    assert readiness.generation == "not_tested"
    # TASK-34100.2 AC#2: named for what the listing proved -- the key.
    assert readiness_words(readiness) == "Key verified 09:07"


def _accepted_listing_owner(*model_ids: str) -> ProviderConnectionEvidence:
    owner = ProviderConnectionEvidence()
    owner.publish(
        ProviderTestEvidence(
            OPENAI,
            "reachable",
            model_ids,
            credential="listing_accepted",
            observed_at=SEEN,
        ),
        order=1,
    )
    return owner


def _openai_readiness(model: str | None, owner) -> ConsoleSettingsReadiness:
    return build_console_settings_readiness(
        ConsoleSessionSettings(provider="openai", model=model),
        app_config=OPENAI_CONFIG,
        environ={},
        connection_evidence=owner,
    )


def test_a_key_check_verifies_only_the_models_its_listing_returned():
    """TASK-33005.11 AC#1/#4: one accepted key check listed gpt-4o and
    gpt-4o-mini. The listed model reads verified (the control); a model the
    listing did not return keeps a weaker word, still timed, since the key
    was accepted and the server answered at 09:07 -- never 'verified', which
    claimed that this model will answer."""
    owner = _accepted_listing_owner("gpt-4o", "gpt-4o-mini")

    listed = _openai_readiness("gpt-4o", owner)
    unlisted = _openai_readiness("gpt-5.6-terra", owner)

    # TASK-47879 (rewritten on purpose): a whole listing that names other
    # models now reads "unlisted"; a cloud key check's word is unchanged.
    assert (listed.model, unlisted.model) == ("confirmed", "unlisted")
    # TASK-34100.2 AC#2 (rewritten on purpose): a listing proves the key, not
    # a reply, so the listed model reads 'Key verified', never 'Ready ·
    # verified'.
    assert readiness_words(listed) == "Key verified 09:07"
    assert readiness_words(unlisted) == "Ready · reachable 09:07"
    # The setup verdict reads its Model facet the same way.
    for facet, word in (
        ("confirmed", "Key verified"),
        ("unconfirmed", "Ready · reachable"),
        ("unlisted", "Ready · reachable"),
    ):
        assert verdict_readiness_words(
            _snapshot(endpoint="reachable", model=facet),
            owner.evidence_for(OPENAI),
        ) == f"{word} 09:07"


def test_one_provider_readiness_words_each_listed_model_by_its_own_listing():
    """TASK-33005.11 AC#2: Switch model resolves one readiness per provider
    (for its representative model) and words every row from it, so a row
    reads its own model against the listing, whichever model the readiness
    was built for. A paid test still verifies only the model it sent
    (Qodo #2958), and a blocked provider reads its blocker on every row."""
    owner = _accepted_listing_owner("gpt-4o")
    for representative in ("gpt-4o", "gpt-5.6-terra"):
        provider_readiness = _openai_readiness(representative, owner)
        assert model_readiness_words(provider_readiness, "gpt-4o") == (
            "Key verified 09:07"  # TASK-34100.2 AC#2 (rewritten on purpose)
        )
        assert model_readiness_words(provider_readiness, "gpt-5.6-terra") == (
            "Ready · reachable 09:07"
        )

    paid = ProviderConnectionEvidence()
    paid.publish(
        ProviderTestEvidence(
            LLAMA,
            "reachable",
            ("model-a", "model-b"),
            generation="succeeded",
            generation_model="model-a",
            observed_at=SEEN,
            generation_observed_at=SEEN.replace(minute=30),
        ),
        order=1,
    )
    local = build_console_settings_readiness(
        ConsoleSessionSettings(provider="llama_cpp", model="model-a"),
        app_config=LLAMA_CONFIG,
        environ={},
        connection_evidence=paid,
    )
    assert model_readiness_words(local, "model-a") == "Ready · verified 09:30"
    assert model_readiness_words(local, "model-b") == "Ready · reachable 09:07"

    no_key = build_console_settings_readiness(
        ConsoleSessionSettings(provider="openai", model="gpt-4o"),
        app_config={"api_settings": {"openai": {}}},
        environ={},
        connection_evidence=owner,
    )
    assert model_readiness_words(no_key, "gpt-5.6-terra") == "Not ready · no key"


def test_a_public_cloud_listing_without_key_acceptance_stays_not_tested():
    """AC#4: OpenRouter's catalog needs no key, so it proves nothing about one."""
    key = "sk-or-test-readiness-words"
    identity = _identity("openrouter", "https://openrouter.ai/api/v1", key)
    readiness = _console(
        "openrouter",
        {"api_settings": {"openrouter": {"api_key": key}}},
        ProviderTestEvidence(identity, "reachable", ("model-a",), observed_at=SEEN),
    )

    assert readiness.endpoint == "reachable"
    assert readiness_words(readiness) == "Ready · not tested"


def test_a_url_endpoint_reads_reachable_even_when_its_listing_took_a_key():
    """Ruling 9: a self-hosted server may ignore auth, so it is never verified."""
    key = "sk-vllm-readiness-words"
    identity = _identity("vllm", "http://127.0.0.1:8000", key)
    readiness = _console(
        "vllm",
        {"api_settings": {"vllm": {"api_url": "http://127.0.0.1:8000", "api_key": key}}},
        ProviderTestEvidence(
            identity,
            "reachable",
            ("model-a",),
            credential="listing_accepted",
            observed_at=SEEN,
        ),
    )

    assert readiness_words(readiness) == "Ready · reachable 09:07"


def test_a_successful_paid_test_reads_verified():
    """AC#2: a successful paid generation is the other source of 'verified'."""
    readiness = _console(
        "llama_cpp",
        LLAMA_CONFIG,
        # Review round 1 (rewritten on purpose): the paid test's own time.
        # Qodo #2958 (rewritten on purpose): and the model it tested.
        ProviderTestEvidence(
            LLAMA,
            "not_tested",
            (),
            generation="succeeded",
            generation_model="model-a",
            generation_observed_at=SEEN,
        ),
    )

    assert readiness_words(readiness) == "Ready · verified 09:07"


def test_listing_acceptance_is_recorded_apart_from_generation(monkeypatch):
    """AC#6/#9: the listing records 'listing_accepted' at the local settle
    time; only a successful paid generation makes it 'authenticated'."""
    monkeypatch.setattr(evidence_module, "_local_now", lambda: SEEN)
    app = type("App", (), {})()
    store = ProviderTestEvidenceStore(lambda: app)
    owner = provider_connection_evidence(app)

    store.settle(
        store.begin(OPENAI),
        ProviderProbeResult("reachable", ("model-a",), key_accepted=True),
    )
    listed = owner.evidence_for(OPENAI)
    assert (listed.credential, listed.generation) == ("listing_accepted", "not_tested")
    assert listed.observed_at == SEEN

    store.settle_generation(
        store.begin_generation(OPENAI), ProviderGenerationProbeResult("succeeded")
    )
    assert owner.evidence_for(OPENAI).credential == "authenticated"

    # A later refused listing keeps the paid result it did not observe.
    store.settle(store.begin(OPENAI), ProviderProbeResult("unreachable", (), "timeout"))
    assert owner.evidence_for(OPENAI).credential == "authenticated"


def test_a_refused_listing_replaces_an_earlier_acceptance():
    owner = ProviderConnectionEvidence()
    owner.publish(
        ProviderTestEvidence(OPENAI, "reachable", (), credential="listing_accepted"),
        order=1,
    )
    owner.publish(ProviderTestEvidence(OPENAI, "unreachable", (), "unauthorized"), order=2)

    assert owner.evidence_for(OPENAI).credential == "present_unverified"


def test_listing_acceptance_needs_a_key_and_an_answer():
    with pytest.raises(ValueError):
        ProviderProbeResult("unreachable", (), "timeout", key_accepted=True)
    with pytest.raises(ValueError):
        ProviderTestEvidence(
            OPENAI, "unreachable", (), "timeout", credential="listing_accepted"
        )
    keyless = ProviderTestEvidence(LLAMA, "reachable", (), credential="listing_accepted")
    assert keyless.credential == "not_required"


def _snapshot(**facets) -> ProviderReadinessSnapshot:
    return ProviderReadinessSnapshot(
        **{"configuration": "configured", "endpoint": "not_tested", "model": "unconfirmed", **facets}
    )


@pytest.mark.parametrize(
    ("snapshot", "evidence", "word"),
    [
        (_snapshot(), None, "Ready · not tested"),
        (
            _snapshot(configuration="incomplete", configuration_issue="credential_missing"),
            None,
            "Not ready · no key",
        ),
        (_snapshot(model="missing"), None, "Not ready · no model"),
        (
            _snapshot(endpoint="unreachable", category="connection_refused"),
            ProviderTestEvidence(LLAMA, "unreachable", (), "connection_refused"),
            "Not ready · refused :9099",
        ),
        (
            _snapshot(endpoint="reachable", model="confirmed"),
            ProviderTestEvidence(LLAMA, "reachable", ("model-a",), observed_at=SEEN),
            "Ready · reachable 09:07",
        ),
        (
            _snapshot(endpoint="changed_since_test"),
            ProviderTestEvidence(LLAMA, "reachable", ("model-a",), observed_at=SEEN),
            "Ready · not tested",
        ),
    ],
)
def test_setup_verdicts_read_the_same_words(snapshot, evidence, word):
    """AC#7/#8: Settings' test result reads its verdict through the same map."""
    assert verdict_readiness_words(snapshot, evidence) == word


def test_the_settings_verdict_and_the_console_agree_for_one_connection():
    evidence = ProviderTestEvidence(
        LLAMA, "unreachable", (), "connection_refused", observed_at=SEEN
    )
    console = _console("llama_cpp", LLAMA_CONFIG, evidence)
    setup = verdict_readiness_words(
        _snapshot(endpoint="unreachable", category="connection_refused"), evidence
    )

    assert readiness_words(console) == setup == "Not ready · refused :9099"


@pytest.mark.parametrize(
    ("status", "reason"),
    [("pending", "checking login"), ("expired", "login expired"), ("missing", "no login")],
)
def test_a_claude_subscription_names_its_login_not_a_key(status, reason):
    readiness = ConsoleSettingsReadiness(
        "Missing key",
        "",
        False,
        operability="not_ready",
        blocker="credential_missing",
        recovery_action="configure_credential",
        configuration="incomplete",
        configuration_issue="credential_missing",
        credential="missing",
        subscription_status=status,
    )

    assert readiness_words(readiness) == f"Not ready · {reason}"


def test_words_never_claim_generation_success():
    """AC#5: 'verified'/'reachable' are the only qualifiers; nothing says sent."""
    for word in (
        readiness_words(
            _console(
                "openai",
                OPENAI_CONFIG,
                ProviderTestEvidence(
                    OPENAI, "reachable", (), credential="listing_accepted", observed_at=SEEN
                ),
            )
        ),
        readiness_words(
            _console(
                "llama_cpp",
                LLAMA_CONFIG,
                ProviderTestEvidence(LLAMA, "reachable", (), observed_at=SEEN),
            )
        ),
    ):
        assert not re.search(r"generat|sent|works|succe", word, re.IGNORECASE), word


# -- Review round 1 -----------------------------------------------------------


@pytest.mark.parametrize("category", ["connection_refused", "timeout", "unauthorized"])
def test_a_missing_model_outranks_a_failed_listing_on_every_surface(category):
    """AC#8 (review round 1): Settings ranked the failed listing first and the
    Console the missing model, so one connection read two words. Both now
    follow the Console's blocker precedence."""
    evidence = ProviderTestEvidence(LLAMA, "unreachable", (), category, observed_at=SEEN)
    owner = ProviderConnectionEvidence()
    owner.publish(evidence, order=1)
    console = build_console_settings_readiness(
        ConsoleSessionSettings(provider="llama_cpp", model=None),
        app_config=LLAMA_CONFIG,
        environ={},
        connection_evidence=owner,
    )
    setup = verdict_readiness_words(
        _snapshot(endpoint="unreachable", category=category, model="missing"), evidence
    )

    assert console.blocker == "model_missing"
    assert readiness_words(console) == setup == "Not ready · no model"


@pytest.mark.parametrize(
    ("facets", "word"),
    [
        ({"endpoint": "testing", "model": "missing"}, "Not ready · no model"),
        (
            {"endpoint": "model_listing_unavailable", "model": "missing"},
            "Not ready · no model",
        ),
        ({"endpoint": "changed_since_test", "model": "missing"}, "Not ready · no model"),
        (
            {
                "endpoint": "changed_since_test",
                "configuration": "incomplete",
                "configuration_issue": "credential_missing",
            },
            "Not ready · no key",
        ),
    ],
)
def test_a_blocker_is_never_hidden_by_a_running_or_stale_test(facets, word):
    """TASK-30011 AC#2: Ready means no known blocker, whatever the test state."""
    assert verdict_readiness_words(_snapshot(**facets)) == word


def test_reachable_keeps_the_listing_time_when_a_later_generation_fails(monkeypatch):
    """AC#9 (review round 1): a generation settle restamped the one time, so
    a listing answered at 09:00 read 'reachable 09:30' -- the moment a
    generation then failed to connect."""
    times = iter(
        [datetime(2026, 10, 1, 9, 0).astimezone(), datetime(2026, 10, 1, 9, 30).astimezone()]
    )
    monkeypatch.setattr(evidence_module, "_local_now", lambda: next(times))
    app = type("App", (), {})()
    store = ProviderTestEvidenceStore(lambda: app)
    store.settle(store.begin(LLAMA), ProviderProbeResult("reachable", ("model-a",)))
    store.settle_generation(
        store.begin_generation(LLAMA),
        ProviderGenerationProbeResult("failed", "connection_error"),
    )
    shared = provider_connection_evidence(app)
    console = build_console_settings_readiness(
        ConsoleSessionSettings(provider="llama_cpp", model="model-a"),
        app_config=LLAMA_CONFIG,
        environ={},
        connection_evidence=shared,
    )
    setup = verdict_readiness_words(
        _snapshot(endpoint="reachable", model="confirmed"), store.evidence_for(LLAMA)
    )

    assert readiness_words(console) == setup == "Ready · reachable 09:00"


def test_verified_by_a_paid_test_reads_the_time_of_that_test(monkeypatch):
    times = iter(
        [datetime(2026, 10, 1, 9, 0).astimezone(), datetime(2026, 10, 1, 9, 30).astimezone()]
    )
    monkeypatch.setattr(evidence_module, "_local_now", lambda: next(times))
    app = type("App", (), {})()
    store = ProviderTestEvidenceStore(lambda: app)
    store.settle(store.begin(LLAMA), ProviderProbeResult("reachable", ("model-a",)))
    store.settle_generation(
        # Qodo #2958 (rewritten on purpose): the test names its model.
        store.begin_generation(LLAMA, model="model-a"),
        ProviderGenerationProbeResult("succeeded"),
    )
    console = _console("llama_cpp", LLAMA_CONFIG, store.evidence_for(LLAMA))

    assert readiness_words(console) == "Ready · verified 09:30"
    assert provider_connection_evidence(app).evidence_for(LLAMA).observed_at.hour == 9
    assert provider_connection_evidence(app).evidence_for(LLAMA).observed_at.minute == 0


@pytest.mark.parametrize(
    ("provider", "identity", "config", "listing", "other"),
    (
        # Keyless: the listing still reads "reachable" for the untested model.
        ("llama_cpp", LLAMA, LLAMA_CONFIG, {}, "Ready · reachable 09:00"),
        # Keyed: the accepted key listing still reads "key verified" at its
        # time (TASK-34100.2: a listing proves the key, never a reply).
        ("openai", OPENAI, OPENAI_CONFIG, {"key_accepted": True}, "Key verified 09:00"),
    ),
)
def test_a_paid_test_verifies_only_the_model_it_tested(
    monkeypatch, provider, identity, config, listing, other
):
    """Qodo #2958 finding 1: a paid test of model-a read model-b, on the same
    provider, endpoint and key, as "verified" at the test's time. The test
    belongs to its model; the listing and the key check do not."""
    times = iter(
        [datetime(2026, 10, 1, 9, 0).astimezone(), datetime(2026, 10, 1, 9, 30).astimezone()]
    )
    monkeypatch.setattr(evidence_module, "_local_now", lambda: next(times))
    app = type("App", (), {})()
    store = ProviderTestEvidenceStore(lambda: app)
    store.settle(
        store.begin(identity),
        ProviderProbeResult("reachable", ("model-a", "model-b"), **listing),
    )
    store.settle_generation(
        store.begin_generation(identity, model="model-a"),
        ProviderGenerationProbeResult("succeeded"),
    )
    owner = provider_connection_evidence(app)

    def word(model: str) -> str:
        return readiness_words(
            build_console_settings_readiness(
                ConsoleSessionSettings(provider=provider, model=model),
                app_config=config,
                environ={},
                connection_evidence=owner,
            )
        )

    assert word("model-a") == "Ready · verified 09:30"
    assert word("model-b") == other


@pytest.mark.parametrize(
    ("provider", "endpoint"),
    [
        ("nvidia", "https://integrate.api.nvidia.com/v1"),
        ("novita", "https://api.novita.ai/openai/v1"),
    ],
)
def test_a_public_listing_never_records_an_accepted_key(provider, endpoint):
    """AC#4 (review round 1): held by the record, not by producer discipline.
    These /models routes answer any key and the provider has no key check, so
    key_accepted proves nothing. (TASK-34100.2: OpenRouter and Hugging Face
    left this set -- discovery checks their key at /api/v1/key and whoami-v2,
    and ``key_check_probe_result`` accepts only after that check passed.)"""
    key = "sk-test-readiness-words-public-listing"
    identity = _identity(provider, endpoint, key)
    app = type("App", (), {})()
    store = ProviderTestEvidenceStore(lambda: app)
    store.settle(
        store.begin(identity),
        ProviderProbeResult("reachable", ("model-a",), key_accepted=True),
    )
    readiness = _console(
        provider,
        {"api_settings": {provider: {"api_key": key, "api_base_url": endpoint}}},
        store.evidence_for(identity),
    )

    assert store.evidence_for(identity).credential == "present_unverified"
    assert readiness.credential == "present_unverified"
    assert readiness_words(readiness) == "Ready · not tested"


@pytest.mark.parametrize(
    ("provider", "endpoint"),
    [
        ("openrouter", "https://openrouter.ai/api/v1"),
        ("huggingface", "https://router.huggingface.co/v1"),
    ],
)
@pytest.mark.parametrize("key_check_passed", [False, True])
def test_a_checked_public_listing_accepts_a_key_only_through_its_key_check(
    provider, endpoint, key_check_passed
):
    """TASK-34100.2 review round 1 (C8): the record still holds the line for
    OpenRouter and Hugging Face. Their listing answers any key, so a listing
    result may accept a key only when it says the provider's authenticated key
    check passed -- not because one producer (``key_check_probe_result``)
    happens to be careful."""
    key = "sk-test-readiness-words-checked-listing"
    identity = _identity(provider, endpoint, key)
    app = type("App", (), {})()
    store = ProviderTestEvidenceStore(lambda: app)
    store.settle(
        store.begin(identity),
        ProviderProbeResult(
            "reachable",
            ("model-a",),
            key_accepted=True,
            key_check_passed=key_check_passed,
        ),
    )
    readiness = _console(
        provider,
        {"api_settings": {provider: {"api_key": key, "api_base_url": endpoint}}},
        store.evidence_for(identity),
    )

    if key_check_passed:
        assert readiness.credential == "listing_accepted"
        assert readiness_words(readiness).startswith("Key verified ")
    else:
        assert readiness.credential == "present_unverified"
        assert readiness_words(readiness) == "Ready · not tested"
