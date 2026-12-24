---
id: TASK-47879
title: Say when the default model isn't one the server lists
status: Done
created_date: 2026-12-19 21:22
labels:
- settings
- providers
- ux
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Readiness read 'Ready · reachable' while the default model did not exist on the new endpoint (harmless for llama.cpp, which ignores the name, but misleading elsewhere). Trace and record the cause (file:line) before changing behaviour.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 When the server lists models and the default is not among them, readiness says so without blocking servers that ignore model names
- [x] #2 Regression test covers listed, unlisted and name-ignoring servers
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace and record the cause, then failing tests: a reached local listing that names the default model (Ready · reachable), one that names only others (Ready · reachable … · model not listed, still ready), one that names nothing and one capped at the listing limit (both unchanged, since neither proves absence).
2. Add a model facet "unlisted" in `model_facet` (reached listing, read whole, names other models only) and append " · model not listed" in `_ready_words`'s local branch; no verdict blocks on it. Chat settings' Model facet gets its own words.
3. Docs: the Console readiness-word table.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

Cause traced on base 64e6b4b137: `_ready_words`'s local branch (`Chat/console_session_settings.py:3319-3320`, `if endpoint == "reachable" and local: return f"Ready · reachable {when}"`) never reads the model facet, and `model_facet` (`Chat/provider_test_evidence.py:258-276`) has no value for "the listing was read and names other models": anything not confirmed is "unconfirmed", the same as a listing that named nothing.
Fix: a reached local listing that names other models, read whole, now says so without blocking.
- `Chat/provider_test_evidence.py::model_facet`: new facet "unlisted" when the endpoint was reached and the listing holds 1..99 ids (under `_MAX_MODEL_IDS`, so not cut) without this model. An empty or capped listing proves nothing and stays "unconfirmed". `provider_readiness_verdict` treats it like "unconfirmed" (it blocks on neither).
- `Chat/console_session_settings.py`: `model_readiness_words` uses `model_facet` (it repeated the confirmed/unconfirmed test inline); `_ready_words`' local branch appends " · model not listed" for "unlisted". Net-zero lines (4348, at budget). Operability and native send are untouched, so llama.cpp, which answers whatever name it is sent, still sends.
- `Widgets/Console/console_settings_summary.py`: Chat settings' Model facet reads "Selected — not in this server's model list" (its map raised KeyError on an unknown facet).
- Test: `Tests/Chat/test_readiness_words.py::test_a_local_server_listing_other_models_says_so_without_blocking[listed|unlisted|names-nothing|capped]` (asserts the word, `ready_to_send`, native send, and Switch model's per-row word); `WORD` regex gains the new form. Red on base: `'Ready · reachable 09:07' == 'Ready · reac...el not listed'`.
- Pins rewritten on purpose (they read any non-listed model as "unconfirmed"): `Tests/Chat/test_readiness_words.py::test_a_key_check_verifies_only_the_models_its_listing_returned` (a cloud listing's facet is now "unlisted"; its word stays "Ready · reachable"), `Tests/Chat/test_provider_readiness.py::test_provider_readiness_snapshot_confirms_only_returned_model_choice`, `Tests/Chat/test_provider_evidence_hardening.py::test_settings_and_the_snapshot_derive_the_model_facet_one_way` (plus an empty-listing case that stays "unconfirmed").
- `Tests/Chat/test_console_session_settings.py::test_settings_active_compaction_close_anyway_keeps_provider_work_running_and_reopens_fresh` fails the same way on base sources ("Local chat dictionary backend is unavailable.").
- Docs: `Docs/User_Guide/console.md` readiness-word table.
- Review r1: `model_facet` takes the connection's provider and matches through `model_listed` (Ollama: untagged id == `<id>:latest`), passed from provider_readiness, `model_readiness_words` (evidence identity) and Settings (one `facet`, reused for its `unlisted` line; net-zero lines). Test `test_ollama_lists_an_untagged_model_under_its_latest_tag[ollama-latest-tag|llama-cpp-literal]` covers the readiness note and the Chat settings Model row.
- Review r2: `model_listed` drops the Ollama-only gate: for any provider an untagged id is listed when `<id>:latest` is (Custom OpenAI on `127.0.0.1:11434/v1`); a tagged id stays exact. `model_facet` and its three callers lose the provider argument again (net-zero in the budgeted files). The Ollama key set now has one copy, `local_server_discovery.OLLAMA_PROVIDER_KEYS`, imported by the endpoint template modal (domain to presentation, downward); the evidence module no longer needs it. Test: `test_an_untagged_model_is_listed_under_its_latest_tag[custom-endpoint-latest-tag|tagged-id-exact]`.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
