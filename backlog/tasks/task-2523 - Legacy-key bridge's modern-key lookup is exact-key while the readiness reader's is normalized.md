---
id: TASK-2523
title: Legacy-key bridge's modern-key lookup is exact-key while the readiness reader's is normalized
status: Done
assignee:
  - '@claude'
created_date: '2026-08-06 02:19'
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
`[api_settings.OpenAI]`, `[api_settings.open-ai]`, etc. just as well as `[api_settings.openai]`.

A hand-edited config with a non-canonically-cased or -punctuated section header — e.g. `[api_settings.OpenAI]`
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
- [x] A regression test: `[api_settings.OpenAI]` (non-canonical casing) with a real `api_key` is recognized by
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
The bridge now resolves its table the way readiness does: the first `api_settings` key whose `normalize_provider_config_key` form is the provider key (the generic branch of `config.provider_settings_for_key`, which all nine bridged providers take), else the canonical key. It reads the modern key from that table and writes a legacy `[API]` fallback back into it, so `[api_settings.OpenAI]` is honoured and no lowercase duplicate is created. `legacy_api_key_providers` records the name of the table actually filled (the Settings save compares it with the section it writes); for the canonical table that is the same name as before.

- Canonical lowercase case: unchanged (same table name, precedence and write-back). Pinned by the own-key / no-key / no-table / not-a-table cases and by the existing PR-T2 Task 7 and TASK-33641.11 / TASK-33001.15 tests, which pass unchanged.
- Both `[api_settings.<Provider>]` and `[api_settings.<provider>]`: the bridge takes the first in order, as readiness does; asserted against `get_provider_readiness` for all nine providers, both orders, first table keyed or keyless.
- Real loader: the user's file is merged over the shipped template, whose canonical table comes first for 8 of the 9 providers, so there both readers keep reading the shipped table (pinned for `[api_settings.OpenAI]`). Mistral has no shipped `[api_settings.mistral]`, so a hand-written `[api_settings.Mistral]` is the live case: before, readiness showed its key while `mistral_api` and a new `mistral` table got the legacy one.

Files: `tldw_chatbook/config.py` (`_normalize_legacy_provider_api_key`, +7 lines, under the size-ratchet row), `Tests/Chat/test_legacy_api_key_bridge_table_match.py` (new, 44 cases).

Verified on base origin/dev 647f3e6484 (Windows, private-profile runner): the new file had 21 failures on dev's code and 44 passed with the fix. The related files (`test_legacy_api_key_credential_source.py`, `test_provider_readiness.py`, `test_provider_setup_persistence.py`, `test_config_api_key_resolution.py`, `test_summarization_credential_source.py`, `test_config_key_validation.py`, `test_config_encryption_lifecycle.py`, `test_qwencloud.py`) gave 859 passed and 9 failed at `-n 2`. 8 of the 9 are in `test_config_api_key_resolution.py` (`RecoveryRequired: raw_source_selection_changed`) and fail the same way on dev's unchanged `config.py`. The 9th, a QwenCloud retry test, passed when re-run alone and when its file was run on its own (194 passed). `test_module_size_ratchet.py`: 215 passed. Ruff gate (0.16.6): ratchet OK.

Not changed here (pre-existing, separate seams): several handlers read their table by exact key (e.g. `LLM_Calls/mistral.py` reads `api_settings.get("mistral")`), so a call with no explicit key does not see a non-canonical table. Console and the Library RAG path pass the key readiness resolved. `provider_setup_persistence._configured_section_key` prefers an exact table before the first normalized one, a third rule.
<!-- SECTION:NOTES:END -->
