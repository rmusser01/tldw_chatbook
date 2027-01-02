---
id: TASK-47872
title: Keep model-switcher search and Recent rows on ready, current entries
status: Done
created_date: 2026-12-19 21:19
labels:
- console
- providers
- ux
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Searching 'Qwen' put the cursor on a Not-ready Command Code row instead of the only ready match; the Recent row still showed the previous model after the llama.cpp endpoint changed; a typed-model-id row offered to send 'Qwen' to PolyStrata. Trace and record the cause (file:line) before changing behaviour.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Search places the cursor on the best ready match
- [x] #2 Recent rows reflect the provider's current endpoint/model
- [x] #3 Typed-model-id rows are offered only for providers that accept free model ids and are ready
- [x] #4 Regression tests cover each
<!-- AC:END -->

## Implementation Plan

1. Trace each symptom to its line and record it below before changing code.
2. Failing tests first: a Not-ready match out-ranking the only ready one; a RECENT pair the server no longer lists; typed-id rows for a not-ready provider and for a server whose listing names its models.
3. Fix in `console_model_popover.py`: rank ready rows first in `_highlight_target`; drop a RECENT pair (never this chat's own) whose server listing, read under its bound, does not hold it; offer a typed row only when the provider is ready (or only needs a model) and no complete server listing restricts it.
4. Update the Console user guide's Switch model section.

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Causes traced on base 64e6b4b137 (`Widgets/Console/console_model_popover.py`) before any change:
- Search cursor: `_highlight_target` (:1952-1954) ranks every selectable row by `(score, index)` alone, so a NEEDS SETUP row (or a Not-ready RECENT pair) whose id starts with the query (score 1) beats a ready row whose id only contains it (score 2-3), e.g. a gguf path.
- Stale Recent: the RECENT loop in `_build_rows` (:1412-1426) lists every recent (provider, model) pair whatever the provider's server now lists; the readiness probe's listing (`_listing`) is consulted only for READY rows.
- Typed id: `_typed_rows` (:1708-1759) refuses only an id the provider's models already hold (:1746); it never reads the provider's readiness or whether a server listing (authoritative for that server) restricts the ids it serves.

Fix (`console_model_popover.py`):
- `_highlight_target` demotes (`_demoted`) every match that is not a ready provider's pair (a NEEDS SETUP row, a typed id, a pair whose readiness is unknown or Not ready) behind every ready pair, then ranks by score as before (a typed id's 98 keeps it last). A provider Find names exactly (score -1) keeps its lead, so TASK-33641.9's own-row-first rule still holds. A first cut ranked typed rows first-class last outright, which broke `test_a_typed_id_tabbed_into_before_readiness_yields_to_the_catalog_match` (before readiness the typed row must still win over an unknown-readiness pair).
- `_unlisted(key, model)`: the server listing a pick lands on (`_listing`), when read whole (under `MODEL_IDS_MAX_COUNT`), leaves the model out. RECENT skips such a pair unless it is this chat's own.
- `_typed_rows` also refuses a provider whose readiness is known and neither ready nor only missing a model (`_can_take_a_typed_id`), and an id a whole server listing leaves out. While readiness is still unknown the row stays (the commit checks readiness), so a fast Enter keeps working.
- Pinned test rewritten on purpose: `test_find_with_an_unused_legacy_alias_id_ranks_as_any_text[ollama-served]` no longer expects a typed "mistral" row for an Ollama server whose listing names mistral:7b and mistral:instruct (sending "mistral" there would fail); its highlight and Enter are unchanged.
- Pinned test rewritten on purpose: `Tests/UI/test_console_setup_card_switcher.py::test_card_choose_model_opens_switch_model_and_sets_the_new_chat_default` expected a TYPED MODEL ID row for keyless OpenAI that Enter then refused ("Unavailable: ..."); AC#3 offers no such row, so it now asserts the row is absent.
- Regression run (14 switcher files, -n 3): 6 red first; 2 from the first ranking cut (fixed above), 1 the setup-card pin (rewritten), 3 load timeouts that passed re-run alone (`test_console_endpoint_discovery.py::test_shared_evidence_change_refreshes_the_console_once`, `test_console_switch_model_entry_points.py::test_chat_settings_closed_by_esc_leaves_the_focused_widgets_footer`, `test_console_setup_card_switcher.py::test_card_pick_applies_to_this_chat_only_while_a_new_chat_default_works`).
- Tests: `test_find_highlights_the_best_ready_match_over_a_setup_row`, `test_no_typed_id_row_for_a_provider_that_is_not_ready` (Tests/UI/test_console_model_switcher.py), `test_recent_and_typed_rows_follow_what_the_server_lists` (Tests/UI/test_console_switcher_local_probe.py); each red on base for the traced cause.
- Docs: `Docs/User_Guide/console.md` (RECENT bullet, Find ranking, TYPED MODEL ID).
- Review r1: `_unlisted` matches through `provider_test_evidence.model_listed`, so Ollama's `llama3.2:latest` lists a saved `llama3.2` (RECENT and the typed id stay; `test_an_ollama_listing_keeps_an_untagged_recent_and_typed_id`). A provider whose saved key is still encrypted keeps its typed-id row, unpickable, noted "key not readable" (`_key_unreadable`; the note column fits ~20 cells, so the longer "check Settings ▸ Providers" wording did not fit; the provider's NEEDS SETUP row opens Settings). Test `test_a_typed_id_stays_but_cannot_be_picked_while_the_key_is_unreadable`.
- Review r2: under the unpickable typed row a full-width info row reads `<Provider> · Saved API key is still encrypted · re-enter it in Settings ▸ Providers & Models` (plain Text; reuses `STILL_ENCRYPTED_REASON`), since a disabled option takes no focus or tooltip and Find filters out the NEEDS SETUP row. `_unlisted` no longer passes a provider (the `:latest` rule is provider-blind).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
