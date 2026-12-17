---
id: TASK-2523
title: Legacy-key bridge's modern-key lookup is exact-key while the readiness reader's is normalized
status: In Progress
assignee:
  - '@claude'
created_date: '2026-08-06 02:19'
updated_date: '2026-12-17 17:30'
labels:
  - config
  - provider-readiness
  - bug
dependencies: []
priority: low
---

## Description

PR-T2 Task 7 added `config.py`'s `_normalize_legacy_provider_api_key()` (`tldw_chatbook/config.py:820-946`) to
make Console's readiness check and the actual provider spend agree on one credential. Its modern-config lookup
is `provider_table = api_settings_section.get(provider_key)` (`config.py:927`) — an **exact-key** dict lookup
against the already-normalized `provider_key` (e.g. `"openai"`).

`Chat/provider_readiness.py`'s own reader, `_provider_settings_for_key()` (`provider_readiness.py:140-155`),
does not do an exact-key lookup — it iterates every key in `api_settings` and compares each one's *normalized*
form (`provider_config_key(str(configured_provider))`) against `provider_key`, so it matches
`[api_settings.OpenAI]` or `[api_settings.OPENAI]` just as well as `[api_settings.openai]`. (Case and outer
whitespace are ignored; spaces and hyphens become underscores, so `[api_settings.open-ai]` normalizes to
`open_ai` and does not match.)

A hand-edited config with a non-canonically-cased section header — e.g. `[api_settings.OpenAI]`
(capital O, matching the shipped `[providers]` display name) — makes the bridge's exact-key `.get("openai")`
miss it entirely. If a legacy `[API] openai_api_key` value also exists, the bridge then falls through to that
legacy value and writes a **new, duplicate** `api_settings["openai"]` table (lowercase) alongside the existing
`api_settings["OpenAI"]` table. `get_provider_readiness` (which reads with the normalized comparison) still
finds the original `OpenAI` table first and reports ready with *that* key, while the legacy `<provider>_api`
spend dict (fed by the bridge's return value) ends up with the *other* key — the exact split PR-T2 exists to
close, reopened by a hand-edited section header.

This is a hand-edit-only scenario today (the shipped default config and the Settings screen both write the
canonical lowercase key), so it has not been observed causing user harm, but it is a real, findable seam.

## Acceptance Criteria

- [x] `_normalize_legacy_provider_api_key`'s modern-config lookup uses the same normalized-key matching
      `_provider_settings_for_key` uses (reuse that function, or an equivalent normalized lookup), instead of
      an exact-key `dict.get`
- [ ] A regression test: `[api_settings.OpenAI]` (non-canonical casing) with a real `api_key` is recognized by
      the bridge as the modern value (no duplicate lowercase table written, no fallback to a legacy `[API]`
      value that might also be present)
- [x] No change to the precedence or write-back behavior already established by PR-T2 Task 7 for the canonical
      lowercase case

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm on origin/dev: the bridge (`config.py::_normalize_legacy_provider_api_key`) reads `api_settings_section.get(provider_key)` while readiness uses `config.provider_settings_for_key` (first table whose normalized name matches; all nine bridged providers take its generic branch).
2. Regression tests first (`Tests/Chat/test_legacy_api_key_bridge_table_match.py`): non-canonical `[api_settings.OpenAI]` with a key (AC#2), the same table without a key plus legacy `[API]`, the canonical lowercase cases unchanged (AC#3), both tables present in both orders for all nine bridged providers (bridge agrees with `get_provider_readiness`), and two real-loader cases (`[api_settings.Mistral]`, which the shipped template lacks; `[api_settings.OpenAI]` beside the shipped `openai` table).
3. Fix: the bridge resolves the table name the way the readiness reader does (first normalized match, else the canonical key), reads from it and writes a legacy fallback back into it, so no duplicate lowercase table is created. The canonical case keeps the same key, so its precedence and write-back are unchanged.
4. Run the new file, the existing bridge/readiness tests, the size ratchet, ruff and preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**AC notes.** AC#1 and AC#3 are met. AC#2 is NOT met in the real app and stays unticked: it holds at the bridge (unit test), but the loader merges the user's file over the shipped template, whose keyless lowercase `[api_settings.openai]` comes first. Readiness reads that table, so the bridge does too: with `[api_settings.OpenAI] api_key = <key>` and `[API] openai_api_key = <old>`, both readers use the old legacy key (or `OPENAI_API_KEY` when set), and the user's explicit key loses, against the documented "modern config wins" precedence. Before this change it was the same, so the OpenAI-casing case is unchanged in the real app; the same holds for the 7 other bridged providers whose template ships a lowercase table. It cannot be fixed inside this task without changing readiness's lookup rule for everyone (prefer a keyed table, or the user's table over the template's) or the loader's merge (fold an alias table into the template's lowercase one, which changes what Settings reads and writes); the bridge alone cannot do it without disagreeing with readiness again. Pinned as known shadowing by `test_a_hand_edited_openai_header_is_shadowed_by_the_shipped_table`. Follow-up: TASK-46306.1 ("alias table shadowed by the template's lowercase table").

**What changed.** The bridge resolves its table the way readiness does: the first `api_settings` key whose `normalize_provider_config_key` form is the provider key (the generic branch of `config.provider_settings_for_key`, which all nine bridged providers take), else the lowercase key. It reads the modern key from that table and writes a legacy `[API]` fallback into the same table, so no lowercase duplicate is created. `legacy_api_key_providers` records the name of the table actually filled (its only reader, `provider_setup_persistence`, compares it with the section a Settings save writes). For the lowercase table, precedence and write-back are unchanged. The bridge's module comment and docstring now name the alias-table limit for exact-key handlers and point at `LLM_Calls/mistral.py`.

**Live case: mistral**, which ships no `[api_settings.mistral]`, so a hand-written `[api_settings.Mistral]` is the only mistral table:
- Keyed alias plus legacy key. Before: readiness showed the alias key; `mistral_api` and a new `mistral` table held the legacy key, so a no-key `chat_api_call` spent a key readiness did not show. Now: readiness and `mistral_api` both use the alias key; a no-key call raises "Mistral API Key required".
- Keyless alias plus legacy key (the user's only key). Before: readiness not ready (Console blocked), but a no-key call worked, because the bridge's `mistral` table held the key `chat_with_mistral` reads. Now: readiness Ready and Console works; a no-key call raises "Mistral API Key required".
- So merging ships the loud failure in both cases; the open choice is whether the handler fix (look up the table with `provider_settings_for_key`) comes in this PR. Console and Library RAG pass readiness's key and are unaffected.

**Settings save: trade-off introduced here; owner to accept.** `[api_settings.Mistral]` is an exact `_ALIASES` spelling, so a keep-stored save writes the bridged key into that table (tested). `_ownership_for` matches only exact `_ALIASES` spellings, and before this change Settings saw the bridge's lowercase copy, which is gone now. With an all-caps `[api_settings.MISTRAL]` and a legacy `[API] mistral_api_key` (both variants checked on base and on this branch with a scratch probe, not committed):
- Keyless. Base: readiness not ready (Console blocked); Settings saw the bridged lowercase copy and a keep-stored save wrote it into a new `[api_settings.mistral]`. Now: readiness Ready (Console works); Settings shows no key and a keep-stored save raises "Credential setup is invalid."
- Keyed. Base: readiness showed the MISTRAL key while Settings showed and saved the bridged legacy copy. Now: readiness unchanged (the spend dict now matches it); Settings shows no key and the save raises, a pure regression at the Settings surface.
- Exposure needs all of: mistral (the other providers keep the template's lowercase table first); a hand-written header outside the `_ALIASES` spellings; a legacy `[API] mistral_api_key`, which only an old config has; a keep-stored Mistral save, for the error. Nothing in the app or docs writes such a header.
- Fixing it here means a normalised fallback in `_configured_section_key` / `_provider_settings`, which changes Settings' table choice for every provider: the owner's call.

Files: `tldw_chatbook/config.py` (`_normalize_legacy_provider_api_key` and its comments; 9,262 lines after the 2026-12-17 rebase onto dev 4b2bd65944, under its 9,263 row: dev had grown the file by 9, so this change's own comments and table lookup were tightened by 10 lines, behaviour unchanged), `Tests/Chat/test_legacy_api_key_bridge_table_match.py` (new, 48 cases; key comparisons fail with labels, never key values), `Tests/Chat/test_provider_setup_persistence.py` (one keep-stored row for `[api_settings.Mistral]`).

Verified on base origin/dev 647f3e6484 (Windows, private-profile runner): the new rows had 26 failures and 23 passes on dev's `config.py`, and all pass with the fix. With the fix, the new file, all of `test_provider_setup_persistence.py` and `test_module_size_ratchet.py` gave 583 passed (`-n 2`). The earlier run on the same product code (provider readiness, credential source, config API-key resolution and five more files) gave 859 passed and 9 failed: 8 are the local-only `raw_source_selection_changed` failures that also fail on dev's `config.py`, and the 9th, a QwenCloud retry test, passed alone. Ruff gate OK.

Follow-up tasks (filed as TASK-46306.1/.2/.3 under TASK-46306; not changed here): (1) alias table shadowed by the template's lowercase table (AC#2 above); (2) exact-key handlers (`LLM_Calls/mistral.py`, `deepseek.py`, `groq.py`, `openrouter.py`, `chat_with_google` and `chat_with_openai`'s overlay in `LLM_API_Calls.py`) miss an alias table; only mistral can reach it, since the template puts the others' lowercase table first; (3) `provider_setup_persistence` matches only exact `_ALIASES` spellings, so `[api_settings.MISTRAL]` is invisible to Settings (the trade-off above, if the owner accepts it).

**Owner decisions (2026-12-17): "Merge as is".** The owner accepted both Mistral trade-offs from PR #4125's "Decisions for the owner": (1) with a hand-edited `[api_settings.Mistral]` and a legacy `[API] mistral_api_key`, a no-key handler call now fails loudly ("Mistral API Key required"); (2) Settings misses an all-caps `[api_settings.MISTRAL]` (shows no key; a keep-stored save raises "Credential setup is invalid."). Neither is fixed in this PR; TASK-46306.2 (exact-key handlers) and TASK-46306.3 (Settings spellings outside `_ALIASES`) cover them. AC#2 stays unticked and this task stays In Progress (TASK-46306.1).
<!-- SECTION:NOTES:END -->
