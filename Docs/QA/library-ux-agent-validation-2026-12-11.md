# Library review follow-through and agent validation

December 11, 2026 · branch `codex/library-ux-dec11` · base `3a9adfec6a`

This is an engineering evaluation using three LLM agents and targeted tests. Agents inspected the implementation and used synthetic data. They knew the expected paths. There were no human participants, provider requests, paid calls or sends. Test counts measure software behavior. They cannot establish discoverability, task completion rates or preference.

## Findings and rollout

|Review ID|Disposition and verification|
|---|---|
|LIB-UX-001|Landing and rail name the four search types. The Library scope text and exclusions point to the other browsers. Console keeps its own wording. No new owner is queried.|
|002|The panel offers a jump to the first hit from query controls. A rail-focused search repositions evidence on resize. At 24 rows or fewer the rail can replace the duplicate word-search field. Collapsing the rail restores the panel field with the same draft. Answer mode retains its own editor.|
|003|Already fixed in the chosen base by TASK-44148 and ADR-371. Agent reran SQLite reopen and upgrade checks. No duplicate migration.|
|004|Card-only open hint and contextual staging hint. Keyboard regression tests exercise an empty search and a live result.|
|005|Separate Search words and Ask with sources actions, configured retrieval method, storage receipt and staged-evidence instructions. Existing provider notices and scope guards remain authoritative. Storage success does not assert any vector coverage. No new per-record index or network telemetry.|
|006|A visit-scoped return control reuses the existing search and checks owner identity. No replay. The Study screen still owns study work. A Library snapshot is distinct from the passage being read.|
|007|Starter steps and duplicate actions account for available space and rail presentation. Verify the visible control instead of relying on existence in the widget tree.|
|008|An active Collections page with an unknown total does not borrow a misleading prefetched zero.|
|009|Saved pages and Prompt collections are labeled separately. The optional task disclosure links to existing owners. No mixed-type membership or data migration.|
|010|Media and Notes cues distinguish a highlighted row from opened detail. Existing arrow preview and reader actions remain.|
|011|Sequential comparison is testable with Return to results. A second full document pane remains a research alternative. No evidence that its extra navigation cost is justified.|

The full landing offers an optional **Find, continue or add** disclosure. It calls the same guarded row selectors as the rail. The existing shortcuts, aliases, persistent reader choices, approval boundaries and original stores remain in effect. To revert the task disclosure, remove it and its action definitions without migrating data. Keep the independent durability fix. ADR-376 describes the entry and return decision.

## Agent validation by task

|Task in review J|Evidence and gap|
|---|---|
|Add a PDF and explain readiness|Recovery agent exercised import orientation and queue receipts at 80×24, fresh and upgraded stores and retry eligibility. No physical PDF/parser round trip or model indexing run.|
|Find the budget statement and explain omissions|Production CSS Pilot entered through the optional task disclosure, submitted a seeded word and found the expected note after 120, 100, 80, 79 and 81 column resizes. Tests cover empty-state hints, source coverage, mode labels and jumping to a card. No timing estimate for learning what a miss means.|
|Check two sources|Return agent opened the second and first synthetic Media records, using keyboard activation and pointer return. The same result, query and terminal scroll offset were checked after each return with one recorded retrieval. Card focus was seeded. No generated-answer accuracy judgment, long-document comparison or measurement of natural discovery.|
|Continue a draft with a passage|Recovery agent verified fake-provider dispatch uses the staged snapshot, cancellation keeps evidence and focused draft checks pass under the bootstrap test profile. No external submission. Exact upstream embedding destinations and model payloads across all configurations remain unverified.|
|Interrupt and recover a batch|Two independent Python processes used a disposable real SQLite file. Done, skipped, cancelled, failed and held were preserved. Queued, parsing and writing became interrupted. Eligible rows accepted one retry only. This is persistence/recovery testing, not a power interruption of the parser.|
|Resolve an edited file conflict|14 conflict contract cases passed. The full filesystem workflow remains unverified on Windows. Interrupted prose editing and real sync comparison need further platform checks.|
|Restore an item and export only a selection|Two real DB restore cases, keyboard Trash, long-title disambiguation and seven export ID checks passed. These do not prove every file writer on Windows.|
|Resume reading, then Study, using keys|Access agent tested Starter, prompt actions, reader controls and retained scroll. The shell test verifies the Study staging surface. A complete Home → Study → Home traversal, terminal assistive technology and theme contrast need separate verification.|

## Interpretation and remaining checks

The recovery agent reports 42 focused passes including the targeted reruns. A broader adjacent Windows maintenance run had 104 failures, 146 passes and 57 skips. A separate narrower mixed run had 58 passes and 13 failures. These runs overlap. The failures included missing POSIX APIs in Notes fixtures, symlink privileges, file mode, path and line-ending expectations, plus test profile admission errors. Profile-specific UI cases were rerun with consistent isolated roots. The wider failures have not all been diagnosed or shown to be pre-existing.

Ruff reported 39 existing diagnostics across the large Library screen and three older tests. Comparing the diagnostic codes, messages and multiplicities against the base found no additional diagnostics at that check. Use a private disposable Windows TEMP/TMP and the repository profile fixtures. The shared temporary directory may fail the privacy checks. Run only focused suites unless a full sweep is explicitly requested.

### Focused checks

The access agent reports 116 distinct passing cases across runs. The primary search and shell set had 204 passes and two initial failures. Both failed cases subsequently passed after making the intended keyword mode explicit and using the repository bootstrap profile. Four gate tests also passed with the same shell readiness check as the larger suite. Three resume and selector checks passed. The production CSS search and two-source tests were rerun alongside the architecture wiring checks. These groups overlap.

Reproduce with the repository Python environment, a private temporary directory and the standard pytest entry point. Representative files include:

- Tests/UI/test_library_search_orientation.py
- Tests/UI/test_library_evidence_return.py
- Tests/Architecture/test_library_search_rag_wiring.py
- Tests/Library/test_library_rag_state.py
- Tests/Library/test_library_shell_state.py
- Tests/UI/test_library_resume_focus_every_route.py (focused entry selector and hub cases)

The final combined run of search orientation, evidence return and architecture wiring passed all 10 cases. One earlier rerun missed the second pointer return. The persistent control now uses the rapid-click helper to avoid Textual's active-button suppression. Pilot waits for the painted control, asserts that the click lands, and alternates the two hits four times with a single retrieval. Separate tests cover the keyword, semantic and hybrid profile labels.

### Before retiring any navigation path

Run the proposed two counterbalanced formative rounds with new and returning users, keyboard and assistive-technology users, researchers and high-volume operators. Record unprompted completion, actions, focus changes, backtracks, help requests, unintentional retries, correct scope predictions and demonstrated recovery. Keep system wait separate. Compare Continue-first against Find-first and sequential reading against a dual-pane prototype before changing defaults. Stress long texts, thousands of records, unavailable optional services, delayed results, duplicate titles, profile changes, small terminals and session restart. Treat wrong-authority actions, unintended sends, lost edits or false receipts as blockers.
