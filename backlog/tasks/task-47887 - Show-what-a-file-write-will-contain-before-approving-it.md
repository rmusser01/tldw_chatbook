---
id: TASK-47887
title: Show what a file write will contain before approving it
status: Done
created_date: 2026-12-19 21:25
labels:
- console
- agents
- ux
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). The Write file approval's Details is a 3-line pager of raw JSON (captured_targets) with no size or content preview.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A write approval shows the target path, size, whether it creates or overwrites, and a scrollable preview of the content
- [x] #2 Raw arguments remain available in details
- [x] #3 Regression tests cover create and overwrite
- [x] #4 The approver can swap a write preview and its Details to the raw content with one button, and back; that choice is local to the card, never logged or kept, and resets when the round changes
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace what a Write file approval shows today: the header (action and path), plus Details (paged JSON of the captured arguments).
2. Provider: when the local fs_write gate is built (on the run's worker), record whether the target exists, as "create", "overwrite", or "" when unknown. Carry it on MCPPendingCall and in the card payload. The card does not read the disk.
3. Card: for an fs_write row, add a facts line (create/overwrite, line count, byte count) and a read-only, scrollable TextArea preview of the content, bounded at 64 KB. Details stays unchanged and keeps the raw arguments.
4. Tests: provider create/overwrite, and a painted card for create and overwrite. Raise the local_tool_provider size-ratchet row by the change's own lines, with a dated comment. Update the User Guide.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
What was there: a Write file row printed only "Write file · <path>" and the profile line (Widgets/Chat_Widgets/chat_approval_card.py:226-249 `_captured_row_header`). The ordinary row's args line is hidden for captured rows (chat_approval_card.py ~1546-1552), so the content was reachable only through Details, the paged raw JSON (UI/Console_Modules/approval_details.py `iter_redacted_details`). Nothing said whether the file already existed.

Changes:
- Agents/local_approval_state.py: new `write_disposition(path, root)`. It resolves the path through the existing `resolve_workspace_path` choke point (intent="write") and returns "overwrite" for an existing file, "create" for an absent one, and "" for a remote root, a refused path or a non-file. It is not in Tools/local_tool_impls.py because that module is concatenated into the remote worker bundle: putting it there turned test_remote_worker_bundle's rebuild check red.
- Agents/local_tool_provider.py `pending_gate_for`: stamps `write_disposition` on an fs_write gate, using the admitted root, or the provider root when there is no admission. This runs where the gate is built (the run's worker), so the card never stats. +5 lines. The size-ratchet row was raised 5,673 -> 5,678 with a dated comment (owner rule: raise by the change's own lines).
- Agents/mcp_tool_provider.py: `MCPPendingCall.write_disposition: str = ""`. Chat/approval_presentation.py `_build_approval_payload` adds it to each call entry.
- chat_approval_card.py `_write_preview_children`: for a tool_name == "fs_write" row with string content, it adds a facts line ("Creates a new file" / "Overwrites the existing file" / "Writes the file" · N lines · N bytes, plus a note when the preview is cut at 64 KB) and a read-only TextArea of the content. The preview applies Details' literal treatment, which escapes bidi and line-separator controls. A single fs_write row, or a row that holds a preview, is always rebuilt and never patched in place by `_update_mounted_single_row`, so a preview can never go stale. That guard is two plain checks, not one comma selector. The first draft used `row.query(".approval-row-full-command, .approval-row-write-preview")`, and with it Tests/UI/test_console_approval_compact_layout.py::test_approval_focus_enter_keeps_real_composer_draft failed 3 of 3 runs: eight Tabs no longer reached Allow once / Deny. It passed in each of three runs that lacked the selector: the card at HEAD, this card minus the guard, and the two-check form. The cause inside Textual's selector-list query was not traced.
- css/features/_console_approvals.tcss: `.approval-row-write-facts` (auto height) and `.approval-row-write-preview` (10 rows, min 3). The bundle was regenerated.
- Raw arguments: Details is untouched and still opens from the row.

Tests (red on the base: MCPPendingCall had no write_disposition):
- Tests/Agents/test_local_tool_provider.py::test_fs_write_gate_says_whether_it_creates_or_overwrites[False-create|True-overwrite]: the gate says create/overwrite, the file is untouched, and a read gate carries "".
- Tests/UI/test_approval_interaction.py::test_write_card_shows_size_disposition_and_content[create|overwrite] (in the PR-gate census): painted card with the shipping CSS. Facts line, preview text, read-only, at least 3 rows tall, Details opener present.

- Tests/Tools/test_admitted_root_consumer_census.py: pinned the display-only `.root` reads that TASK-47886 and this task add in local and virtual pending_gate_for (2 and 1). Both handle RemoteRoot. The census test is still red, as it is on the base, because of other stale sites (local_tool_dispatch, ordinary_tree, workflow_task_scope and others) that this task does not touch.

Tools/Agents suites (external_file_scan, remote_executor_loopback, remote_executor_ssh, wrong_file_hazard, workspace_file_roots, admitted_root_consumer_census, remote_worker_bundle, local_tool_provider), -n 3: 18 failed on the branch and 20 on the base sources. The same 18 node ids fail on both; the base's extra two are this task's new tests.

Docs: Docs/User_Guide/console/agent-runs-and-tools.md (approval card section).
Review fixes (2026-12-20, independent review of 833ac8d952..HEAD):
- Major 1, control characters passed through. The preview escaped only Cf/Zl/Zp/Cs, so ESC, CSI, OSC 52, NUL, DEL and C1 reached the terminal. It now escapes every Cc except newline and tab (`display_literal(..., keep="\n\t")`). The comment that claimed "same treatment as Details" is gone.
- Major 2, a lone surrogate wedged the card. `_bounded_text` and the byte count raised `UnicodeEncodeError` inside `set_batch`, after the round id was stored, so every later sync returned early. The facts line and the preview are now built on the run's worker in `approval_presentation._write_preview`, beside the disposition. Counts use `surrogatepass`, the preview escapes before it is cut at 64 KB on a character boundary, and the card only places two ready strings. `_bounded_text` escapes surrogates (the raw-shell command path too). `set_batch` now wraps `_render_batch` and forgets the round id if building fails, so the next sync rebuilds.
- Minor 4, disposition. `write_disposition(args, root)` returns `dry_run` for a dry run and `refused` when `expected_absent` meets an existing file. It runs in `_resolve_pending_gate` via `place_local_gate`, so invoke-time gates no longer say "Writes the file". A later fs_write in the same batch to a path an earlier one writes (same root alias, same path after normpath) says "Creates the file, or overwrites it if an earlier call here writes it first". A `ponytail:` note records that differently spelled paths (absolute against relative) are not matched.
- Minor 5, redaction. The preview is redacted with `redact_mapping`, as Details is.
- Tests (each fails with its fix reverted; the escape and redaction ones were also mutation-checked): `Tests/Chat/test_approval_display_controls.py` (controls, bidi and zero-width escapes; lone surrogate; 64 KB cut on 2- and 4-byte UTF-8; redaction; every disposition including the "Writes the file" fallback; the repeated path); `Tests/Agents/test_local_tool_provider.py` (dry_run and expected_absent dispositions; the invoke-time gate); `Tests/UI/test_approval_interaction.py` (a lone surrogate still offers the decision; a row that fails to build does not wedge the card).
- Size: `local_tool_provider.py` 5,673 -> 5,664 (exact), and the branch's +5 raise is gone. `chat_screen.py` is pinned at its exact 24,669.
Review-fix verification (2026-12-20, fix/console-ux-E-chrome on 3999c0b001 plus these fixes): 80 affected test files at `-n 3` gave 3,567 passed, 31 failed and 1 skipped. Of the 31: 22 are `test_console_parallel_runs` RecoveryRequired (no bootstrap marker, also red on base); 1 is the admitted-root census, whose remaining rows are in files the branch does not touch; 6 also fail on the pre-change sources (wrong_file_hazard x3, workspace_file_roots x2, probe_17500); 2 were load flakes that pass alone (workflow_task_scope, buddy). Size ratchets, serial: only the base rows for llm_screen.py and Model_Artifacts/service.py fail. ruff F, ruff_gate, the markup check and preflight pass.
Second review fixes (2026-12-20, focused review of 918e07299b):
- Major, the preview was redacted as one whole value. A single key-shaped token anywhere (a fake `sk-…` in a comment) turned the whole preview and Details into `***`, with nothing said, so a prompt-injected model could make the approver decide blind on a malicious Makefile or git hook. New `MCP/redaction.redact_text_spans` replaces each credential-shaped span of the full content before the cut. A private-key block is hidden from header to END (or to the end of the text), not just its header. The facts line adds "N secret(s) hidden". Details span-redacts each top-level string value first (`approval_details.iter_redacted_details`), so the two match. `_redact_value` sends a value through `urlsplit` whole only when the entire value is a URL. urlsplit drops tabs and line breaks, so a URL with an injected `\n` still counts; that case is pinned in `test_approval_details_privacy`, which caught a first, too-broad version. Text with other whitespace, such as YAML that starts with `name:`, has each `scheme://` URL inside it redacted on its own (`_redact_url_spans`), so a `?token=` is hidden and the lines are kept. `redact_text_spans` runs the same URL pass, so those URLs count toward "N secrets hidden".
- Minor, `_write_previews` puts a path in `seen` only for create, overwrite or unknown dispositions; dry runs and refused writes no longer count. A repeated `expected_absent` create reads "Creates the file; refused if an earlier call here creates it first".
- Minor, `set_batch` no longer re-raises a row failure. It logs only the error type and keeps the round-id reset, because `sync_task_resume_state` swallows only `QueryError`. A `QueryError` (an unmounted card) still propagates, so that caller reports the sync undone (pinned by `test_set_batch_does_not_half_apply_when_the_body_is_missing`). The new warning row is in `Docs/security/production-diagnostic-inventory.json`. It interpolates only `type(exc).__name__`.
- Minor, the preview folds CRLF to LF (a lone `\r` still shows). The 64 KB cut works per escaped character, so it never splits an escape.
- Tests (`Tests/Chat/test_approval_display_controls.py`): a fake key in a large Makefile leaves the rest readable with "1 secret hidden", in both the preview and Details; YAML keeps its lines with its `?token=` hidden; a secret across the 64 KB cut stays hidden (mutation-checked: redacting after the cut leaks `sk-ant-api`); CRLF folding; the escape-safe cut; dry-run, create and guarded repeats. `Tests/UI/test_approval_interaction.py::test_a_row_that_fails_to_build_does_not_wedge_the_card` now runs through the real caller, `ChatTaskCards.sync_state`: nothing escapes, only `RuntimeError` is logged (never the message), and the next sync rebuilds.
Security review fixes (2026-12-20, review of 328cf0e00d, 1 Critical, 3 Major, 3 Minor):
- Critical, a planted PEM header hid the code after it: the span-mode block pattern ended at `\Z` and accepted any body. In `redact_text_spans` a block is now hidden whole only when every line between BEGIN and END is base64 in whole quads, a PGP checksum, an allowlisted RFC 1421 or armor header with a plain value (no parentheses or quotes, so a Python annotation cannot pass), or blank. It ends at the first other line and never at `\Z`; otherwise only the BEGIN marker is hidden. Lines may be separated by literal `\n` escapes, as in a service-account JSON. The facts line adds "(N lines)".
- Major, spans shorter than their secrets: token matches now run to the end of their token. Userinfo is cut at the last `@` (a new span pattern; the first-`@` credential pattern is detection-only). A free-text assignment pattern (`<secret word>[:=]value`, the `_SECRET_KEY_RE` words plus `access_key`, with `token` excluding `tokens` and `tokenizer`) hides plain quoted, JSON and bare values. Values containing `$`, backticks, parentheses, pipes or brackets, and keys inside a URL authority, are left alone, so `TOKEN="$(curl…)"`, `password = os.environ[...]` and `x-access-token:` userinfo stay readable or are handled by the userinfo span.
- Major, `redact_mapping` regression: a value that starts like a URL but is not entirely one is now `***` when `_redact_url` would change it. That is how mapping and log callers behaved before. Span mode is used only by the write preview and by Details for top-level non-secret-key strings, which Details overrides after `redact_mapping`.
- Major, ReDoS: the token and credential-URI patterns use lookbehinds instead of `\b`, with possessive quantifiers. The URL-span pattern uses `(?<![a-z0-9+.-])`. Token tails are extended right to left, so no stretch of text is scanned twice. The preview redacts at most `WRITE_PREVIEW_REDACT_CHARS` (80 KB), and anything past that is reported as cut. On 64 KB adversarial input under 3-worker load, the old patterns took 45.6 s (credential URI on `a.`), 43.4 s (`sk-`), 19.5 s (`-AKIA`) and 4.8 s (JWT on `-eyJ`). Every free-text pattern now finishes in 0.1 s or less, and `redact_text_spans` and `redact_mapping` in about 0.1 s.
- Minor, a dead card: a row that fails to build now denies the round at once, with the reason "The approval card could not show this request.". The card title says so and its controls are disabled. A `QueryError` still goes to the caller. A finishing round is never denied.
- Minor, the count: it now counts merged spans, so a `ghp_` token inside credential userinfo counts once. A URL rewrite that overlaps a hidden span adds nothing.
- Unparseable URLs (`http://[;curl…`) are no longer hidden in span mode; they stay readable.
- A URL whose query value was already hidden by a span is rebuilt as the URL parser writes it (`%2A%2A%2A`), so Details still matches the captured target line (`test_complete_details_pages_redact_captured_nested_urls_and_preserve_originals` caught the `***` form). The renamed card test is updated in `scripts/ui_pr_gate_census.txt`.
- Tests: the reviewer's repros (`leak1.py`, `cmp_url.py`, `redos*.py`) are now tests in `Tests/Chat/test_approval_display_controls.py` and `Tests/MCP/test_redaction.py`. That covers the timing bound on 13 adversarial 64 KB inputs over every free-text pattern and the end-to-end functions; the regression through `redact_mapping`; PEM unterminated, fake-pair, real-block and escaped-newline cases; and span ends, assignments, code left readable, the merged count and the prefix bound. `test_a_row_that_fails_to_build_denies_the_round_with_a_reason` runs through `ChatTaskCards.sync_state`. Mutation checks: restoring the old PEM block regex, removing the token-tail extension, or removing the mapping fallback each turns its tests red.
Security re-review fixes (2026-12-20, review of 83cb1419de: 1 Critical, 3 Major, 3 Minor). The owner's call: the approver's sight of what a write does outranks hiding a secret.
- Reveal control (round 6 dropped the ctrl+r chord): the **Show hidden** button under a preview that hid or cut something swaps every write preview of the round and Details to the raw content; **Hide again** swaps back. `_write_preview` adds `raw` (the same 64 KB prefix, unredacted, escaped the same way) only then. The state is a card attribute, reset when the round id changes, never in the saved presentation state, never logged. The Details controller re-requests the current page with `reveal=True`, which skips redaction and the cap. The facts line ends "N hidden (L lines) · Show hidden below".
- Critical, real OpenSSH keys showed in full (ssh-keygen wraps at 70, not whole quads). The PEM grammar is gone. `_key_block_spans` hides a BEGIN..END block whole only when its body decodes to exactly one key: DER whose SEQUENCE length is the decoded length, `openssh-key-v1` whose fields parse to the end, OpenPGP packets that parse to the end, or whole cipher blocks under strict `Proc-Type`/`DEK-Info` headers. Lines may be any one width (the last may be shorter) and may carry string-literal quotes. Otherwise only the markers and base64 runs of 40 or more are hidden. PGP armor headers stay visible. This also closes Major 3 (the planted bash block now shows its code).
- Major 2, ReDoS: assignment keys and values are bounded to 256 and a bare value holds no `=`. Details redacts only the first 64 K characters of a text value, like the preview, and says how many more the raw view has. At load average ~60, best of three: `"token=" * N + "("` at 64 KB takes 0.016 s (was 4.3 s), the worst 64 KB case 0.05 s, and 1 MB through Details or the preview at most 0.13 s (Details was about 20 minutes).
- Major 4 and Minor 6, the secret-name rule hides only literal values: single-quoted always, double-quoted unless it runs `$(`, `${` or a backtick, and a bare value that is not an identifier, dotted name, hostname, number, URL, call or `$` expansion. A URL query value (`?token=`, `&token=`) is always a literal. The keys `pass`, `pwd`, `db_pass` and `passwd` count. A bare identifier (`pwd=hunter2`) and multi-line YAML/TOML values stay visible; the User Guide says so and the reveal covers them.
- Minor 5: `redact_text_spans(text, limit=)` reads `limit` plus 16 K and returns only output from the first `limit` original characters, so hidden blocks shrinking the text can no longer pull a later secret's head into the preview.
- Minor 7: the title says "so it was denied" only when a deny was posted; otherwise "Couldn't show this request. Deny it or ask again."
- Minor 7 also pins the round id whenever the card cannot show a round, so a re-sync of it keeps the notice instead of rebuilding on every poll. `Tests/Architecture/test_timer_path_static_update_inventory.py` had been red since this stream split `set_batch` into `_render_batch` (it was not in the earlier rounds' runs): its two card entries now name `_render_batch`, and `_deny_unshowable` and `_disable_batch_submit_controls` are classified.
- `Tests/UI/test_approval_details.py::test_paged_arguments_reconstruct_complete_redacted_capture` now expects the capped redacted content and checks that the raw view rebuilds all 1 MB.
- Tests: the reviewer's `r2_*.py` scripts are now tests. Keys are made at test time with `cryptography` (ed25519 and RSA rewrapped to 70, PKCS#8, encrypted EC), so no key material is checked in. Each fix was mutation-checked (14 mutations, each turns its test red).
- Verification (fix/console-ux-E-chrome on 83cb1419de plus these fixes, 2026-12-20): 82 affected files at `-n 3` gave 3,945 passed, 42 failed, 1 skipped. One failure was mine (the Details paging test above, updated). The rest are known base reds (`test_console_parallel_runs`, skill_script_confirm_card, ask_user_typed_answers, wrong_file_hazard, workspace_file_roots, probe_17500, console_task_panel, the admitted-root census, chat_create_confirm_card) or load flakes that pass when run alone (`test_mcp_workbench`, a workspace executor deadline test). The card, Details and redaction suites then gave 448 passed. Both size ratchets pass serially, as do ruff F, ruff_gate, the markup check and preflight.
Security re-review round 6 (2026-12-21, review of adbf706f44: 2 Major, 4 Minor).
- Major 1, ADR-299: ctrl+r is a forbidden app key (history search), so the binding and `REVEAL_KEY` are gone. The focusable **Show hidden** button is the only control, and the facts line ends "N hidden · Show hidden below".
- Major 2, identifier-shaped secrets: `_literal_span` now reads the line's shape. On a config line (an env `UPPER_KEY=value` anywhere, or `key=value` / `key: value` at the start of a line, after an optional `export ` or `- `), a bare word is hidden. On a YAML line, the hide runs to a `#` comment, so a passphrase with spaces is hidden too. In code (`key = value`, or a value followed by `,` `)` `]` `}`), a variable stays visible but a word containing a digit is hidden. URLs, expansions, dotted names, hostnames, numbers and true/false/null/none/yes/no/on/off stay visible everywhere.
- Minor 3: the raw view lifts only the write's `content` span redaction (`iter_redacted_details(raw_text=...)`). Keyed secrets, headers, argv and other rows stay redacted. The card sets `raw_text` only for rows whose write preview has a raw view. While testing this, the captured "Parameters preview" target turned out to show `argv` `--token VALUE` pairs for any provider other than virtual_cli. `_display_target` now runs `redact_args` on a string argv, as Details does.
- Minor 4: Details says "…[N more characters; Show hidden to see them]" only for the revealable content. Any other long text says "…[first 64 KB shown; N more characters]".
- Minor 5: **Hide again** is handled before the submitted/finishing guard, so it works after a decision; showing still needs an open round. `_deny_unshowable` removes the previous rows, and its no-deny title is now "Couldn't show this request, and this card can't answer it.".
- Minor 6: in an unverified block, a short base64 line (padding allowed) right after a hidden 40+ run is hidden too (`_KEY_TAIL_RE`), so a corrupted key's last line no longer shows. Accepted and documented: a forged block of short lines that decodes like a key still hides whole; its line count shows and Show hidden opens it.
- Tests: the five identifier cases and the reviewer's must-stay-visible lines are parametrized cases, along with passphrase, dict-entry, kwarg, off-line-start env and annotation cases. There are unit tests for raw_text and the Details markers, and UI tests for: ctrl+r doing nothing, Hide again after an answer, an unshowable round clearing its rows, and another row's Details staying redacted. The tail test covers newline and JSON-escaped bodies. `test_a_short_line_inside_a_key_body_stays_visible` now splits the first body line, since a short line after a run is hidden by design. Each of 19 mutations turns its test red. Timing at load ~60, best of three: 1 MB of config lines, YAML passphrase lines or key-tail shapes takes 0.03 to 0.06 s capped (under 1 s uncapped).
- Verification (fix/console-ux-E-chrome on adbf706f44 plus these fixes, 2026-12-21): 82 affected files at `-n 3` gave 3,968 passed, 47 failed, 1 skipped. None of the failures is mine: 37 are the known base reds, 5 are `test_mcp_workbench` load flakes, and 4 more pass when run alone. The last, `test_console_tools_inspector_wiring.py::test_corrupt_overrides_surface_recovery_required_collapsed_and_reset_recovers_db`, also fails 2 of 4 runs on the base sources. Both size ratchets and the timer-path inventory pass serially (265 passed). Ruff F, ruff_gate, the markup check and preflight all pass.
Security re-review round 7 (2026-12-21, review of b31cf51b3e: 3 Major, 2 Minor). The line-shape and identifier heuristics are deleted and replaced by two rules, and every repro from rounds 2 to 7 is now a row in one table-driven corpus, `Tests/MCP/test_redaction_corpus.py`.
- Rule A (`is_secret_name`): a value is hidden only when the key's last word names a secret. The key is split on `_ - .` and camelCase, so `DB_PASSWORD`, `clientSecret` and `sessionKey` are secret, while `EXFIL_TOKEN_HOST`, `token_endpoint`, `TOKEN_TTL` and `credential_process` are not.
- Rule B (`_literal_span`): under a secret key, only one inert token is hidden, meaning no whitespace, no shell metacharacter, and no leading `/`, `./` or `~/`. Shape no longer matters, so `12345678`, `yes`, `my.secret.value` and a Discord token are hidden. A quoted value is hidden whole unless it has `$(`, `${` or a backtick. A `key: value` (or a config `key = value`) must end its line, a flow mapping or a comment, or it stays visible in full. In code (`=` with spaces, or a kwarg), a name without a digit is a variable and stays visible.
- Major 1 (commands under secret-looking keys) and Major 3 (number-, dotted- and keyword-shaped secrets) both follow from Rules A and B. The same rules now drive the whole approval surface through `redact_for_review` (nested mappings, where a secret-named container passes its secrecy to members unless their key names a command) and through `redact_args(secret_name=is_secret_name)` for argv flags. Before this, `--credential-process CMD` and `{"profile": {"credential_process": CMD}}` were still hidden there. Logs and the MCP hub keep the broader `is_secret_key` rule.
- Major 2: Details has no 64 K cap and no markers; every character of every argument is reachable through the existing 4096-character paged TextArea (Next/Previous). Measured on a 1 MB argument, best of three: at load ~56, the span pass took 0.19-0.39 s and the full Details walk 0.30-0.58 s; at load ~90-100, 0.46-0.86 s and 0.82-2.3 s. The megabyte timing test bounds Details at 0.7 s and keeps the preview at 0.5 s.
- Minor 4: `redact_text_spans(config=...)` reads every line as config. It is set for files named `.env*`, `*.ini`, `*.cfg`, `*.conf`, `*.toml`, `*.yaml`, `*.yml`, `*.json` and `*.properties` (`is_config_path`, in the preview and Details), and applies to every line after an INI/TOML `[section]` header. New forms: `local`, `set "K=V"`, `setx K V`, `--flag value`, `curl -u user:pass`, TOML `"""` strings, flow mappings, JSON numbers, and YAML `key: |`/`>` bodies (hidden only when every body line is inert, and only after a colon).
- Minor 5: the target line runs `redact_for_review` on only the field it shows, so a token in a path hides the token and `***/../../.ssh/authorized_keys` keeps the traversal. A write's content is never span-redacted just to build the target, so the preview's bounded-prefix guarantee still holds.
- Tests: the corpus holds 98 MUST_HIDE and 53 MUST_SHOW rows. It replaces the two secret-name tests in `test_redaction.py`. Rows that are now accepted over-hides of an inert word (`password: null`, `TOKEN=true`, `SECRET=settings.SECRET`, `{'Authorization': auth}`, `token: accessToken,`) were dropped. Display-control tests cover a 1 MB plus tail argument, secret-named arguments, nested keys and argv flags, the config hint, an aws `credential_process` preview, and the traversal target. Each of 36 mutations turns its test red.
- Verification (fix/console-ux-E-chrome on b31cf51b3e plus these fixes, 2026-12-21, load 56-110): 83 affected files at `-n 3` gave 4,067 passed, 55 failed, 1 skipped. Two of the failures were mine and are fixed: `_display_target` walked every argument, so it span-redacted a write's whole content (bounded-prefix test) and changed how virtual_cli argv URLs come out (6 `approval_details_privacy` cases). After the fix, the approval, Details, privacy, presentation, review-repair, corpus, value-shape and compact-layout suites gave 394 passed. `test_redaction.py` (megabyte timing included) and the card suite pass serially. The rest are the known base reds, plus `test_mcp_workbench` load flakes: the same test passes, then fails, on the same code, and the set failed 12 of 52 with the round-6 sources swapped in. The hub uses only unchanged helpers. Both size ratchets and the timer-path inventory pass serially (265 passed), as do ruff F, ruff_gate, the markup check and preflight.
Security re-review round 8 (2026-12-21, review of bb60dc08a5: 2 Major, 3 Minor). One classifier (Rule A′, `is_secret_name`) now serves content and structured arguments alike.
- Major 1 (values the approver needs were hidden): a bare `key`, `session` or `auth` is secret only after a qualifier word (`api_key`, `session_key`, `basic_auth`; `_KEY_QUALIFIERS`). `pin` stays secret, but a typed `true`, `false` or `null` is never hidden; numbers still are. A secret-named object passes its secrecy only to members that are neither descriptive (`url`, `type`, `region`, `profile`, `user`, `id`, `expires`, ...) nor command words. `{"Bucket": "prod", "Key": "backups/db.sql"}`, `{"action": "key", "key": "ctrl+alt+Delete"}`, `{"auth": {"type": ..., "url": ...}}` and `{"credentials": {"profile": ..., "region": ...}}` now show. The header names (Authorization, Cookie, Set-Cookie, x-api-key, X-Auth-Token, Proxy-Authorization) stay hidden.
- Major 2 (missed secret names): trailing qualifier words (prod, test, value, data, hash, b64, `v2`, digits, ...) are dropped before the last word decides, so `SECRET_KEY_BASE`, `API_KEY_PROD`, `DB_PASSWORD_TEST`, `password_value`, `apiKeyValue`, `token_b64`, `client_secret_v2` and `password_hash` are secret. `passcode`, `otp` and `jwt` are secret words. A descriptive last word (`_file`, `_url`) is not stripped, so `api_key_file` stays visible.
- Minor 3: a value starting with `!` (a YAML tag such as `!!python/name:os.system`) is not inert, so it shows. Accepted residual: the `password:() { …; }` shell-function trick still hides one inert word on a later `password: word` line; nothing hidden that way can run on its own.
- Minor 4: without a limit, text over 64 K is redacted in windows (`_windows`/`_window_cut`). Each cut is at the start of an unindented line (so it ends any YAML block scalar), outside a `"""` string, and outside a BEGIN..END block read as `_key_block_spans` reads one (the END must match its BEGIN's label; a block without one runs to the next BEGIN). A `[section]` in one window carries config mode on. A window is never read as one whole URL, and a text that is one URL is not windowed. Tests check that a key, a `"""` string, a block scalar, a section, an unterminated BEGIN, a mismatched END and a URL-led window across the first cut give the same result as one pass. Ticker stall on 1 MB of multi-line text: median 216 ms one-pass vs 43 ms windowed (idle-ticker floor 14-21 ms, load ~60, 18 cores). Across three shapes, 197-451 ms became 107-133 ms. Accepted residual: single-line text has no safe cut and is still read in one pass (a whitespace cut could split `key: value`), so the reviewer's single-line 2 x 1 MB shapes (`r5_gil`) still stall 98-262 ms at load ~110. The megabyte timing test fails at load ~76 for bb60dc08a5 and this change alike (Details 0.7-1.5 s), and passes serially on a calmer machine.
- While testing, the config hint turned out to show a URL query secret (`?q=a'b&token=VALUE ok` in a `.env`), because the one-token line-end check ran on a query parameter. A `key=value` right after `?` or `&` now reads as a query value in config files too.
- Minor 5: every MUST_HIDE and MUST_SHOW row now runs through `_write_preview`, `iter_redacted_details`, `_display_target` and `redact_text_spans`, with and without the config hint. A row names its own file only where the meaning differs: shell lines are `run.sh`/`run.cmd`, code variable references are `app.py`. The new STRUCTURED table (25 rows) runs `redact_for_review` and Details over the item-1 values (shown), the item-2 names (hidden), header names, booleans and null, and nested pass-down. With bb60dc08a5's classifier swapped in, 20 of its rows fail, including all 10 item-1 cases. Rows: 108 MUST_HIDE, 58 MUST_SHOW, 25 STRUCTURED. Generated keys (OPENSSH, PKCS#8, encrypted EC) run through every surface too. Each of 22 mutations turns its test red.
Failure classification of the round-8 affected run (92 reds at -n 3, 2026-12-21): run alone on head, 49 passed (load flakes); 40 also fail on base 1337708e6d (base reds); 3 were mine. Those 3 are the megabyte timing test this task added: its wall-clock bound failed at load 60-110 for every revision. It now bounds this thread's CPU time (`time.thread_time`), which other processes' load does not inflate; a quadratic step in `_redact_spans` still fails it.
Security re-review round 9 (2026-12-21, review of ee94559b78: 1 Major, 4 Minor).
- Major 1 (quadratic window cut): an END is searched only up to the next BEGIN, as `_key_block_spans` reads one, so a flood of 37k BEGIN lines takes 0.45 s of CPU instead of 5.77 s, with output identical to one pass. A CPU-time test bounds it on redact_text_spans, Details and the card target.
- Minor 2 (`"""` parity): text holding `"""` or `'''` is never windowed, so the parity count is gone. The reviewer's repro (a quoted `'"""'`, then a `"""` secret 64K later) showed 60 lines and now shows none.
- Minor 3 (Rule A): a plural counts as its singular except `tokens` (`max_tokens` shows). `code` is a qualified word like `key`: secret only after pin/otp/mfa/totp/recovery/backup/verification/auth/security/access/sms, so `pin_code`, `mfa_code` and `recovery_codes` hide and `code`, `status_code`, `exit_code` show. (Adding `code` to the trailing qualifiers, as suggested, would have left `mfa_code` and `backup_codes` visible.) In arguments, a `value` whose sibling `name`/`key` names a secret is hidden, and so is the second item of a `[secret_name, x]` pair. In text, a new span pattern reads Kubernetes `- name: X` / `value: y` and JSON `{"name": "X", "value": "y"}`.
- Minor 4 (fifth surface): `summarize_arguments` (finishing rows, and the permission summary service) uses `redact_for_review` with the write's config hint. It reads an 80-character prefix through the new `limit`, and adds an ellipsis when it cut, so a megabyte argument costs the UI thread nothing. Its fallback on a redaction error no longer prints the raw arguments. The corpus runs every content row through it as a prefix check, and checks that Show hidden returns the original exactly in Details (and the escaped prefix in the preview). One row is over 64K.
- Minor 5 (values over lines): a quoted value over lines, a TOML `'''` value and a JSON value on the next line (`"password":\n  "x"`) are hidden. These are stricter than Rule B: a value that reaches past its key's line is hidden only when every line of it is one inert word, as for block scalars, because a quote opened in a comment (`# password: "`) or a `password:` that a shell runs as a command would otherwise hide the shell lines after it. The same holds for `"""`, which before this showed nothing in `# password = """` / `curl … | sh` / `# """`. Such values are read ahead, not consumed, so a refused one leaves the lines inside it to the next match. A window cut skips any line start such a span crosses (a bounded check around the cut, giving up after 16 crossings).
- Rows: 129 MUST_HIDE, 71 MUST_SHOW, 32 STRUCTURED. Each of 26 mutations turns its test red. At load ~25, the 2 x 1 MB Details stall stays at 15-48 ms (round 8: 15-46 ms). Multi-line 1 MB takes about 0.1-0.2 s more CPU, from the name/value pattern's pass.
- Verified 2026-12-21 on fix/console-ux-E-chrome (parent 1fc608d0f3): 90 affected files at -n 3 gave 5435 passed and 37 failed, and all 37 fail on base 1337708e6d too. Both size ratchets and the timer inventory pass serially (265). ruff F, ruff_gate, the markup census and preflight pass.
Security re-review round 10 (2026-12-21, review of 93dbcc84d0: 2 Major, Minors).
- Major 1 (a commented opener hid lines that run): a value that crosses lines (a quoted string over lines, `'''`/`"""`, a JSON value on the next line, a YAML block) is hidden only when its key leads its line (nothing but whitespace, `export`, `-`, `{` or `,` before it, plus the key's own quote) and each of its lines is base64- or hex-shaped. The git `fsmonitor=`, systemd `ExecStartPre=`, `.bashrc` `PATH=`, `reboot` and `'''` repros all show. In each of those repros the closing `# "` line already fails the shape rule, so four more rows test each rule alone: `password: "` then `PATH=…` (the lead is fine, the shape is not), and a commented `password: |` block, `# password: "` then `reboot` then `"`, and `x = 1  # token = '''` (every line is encoded-shaped, so only the lead rule refuses them).
- Major 2 (public keys hidden with no way to read them): a value shaped like a public key (`ssh-ed25519`, `ssh-rsa`, `ssh-dss`, `ecdsa-sha2-`, `sk-ssh-`, `sk-ecdsa-`) is never hidden: not in text spans, `redact_for_review` (Details, target, summary), or `redact_args` (after a secret flag, and inline). Structural: Details has a focusable **Show hidden values** button that shows the open row's arguments raw (headers and nested values too). The controller resets it in `close()`, which also runs on every open, so it never outlives the row. It changes nothing in the write preview or its **Show hidden**. Every set is redacted before the first page, so each page carries the row's count of hidden values, and the status line says "3 values hidden" or "Hidden values shown". The button is disabled when nothing is hidden, and it is never disabled while a page loads, because that moved keyboard focus to Close.
- Minor 3 (a long triple-quoted value leaked where the read was cut): a limited read that has seen a `"""` or `'''` reads on to the next close with `str.find`, bounded by the argument cap. The summary repro (400 base64 lines) and the preview repro (a 26 KB value near 62K) are hidden. Found on the way: a window cut right at a closing quote (`password = "…\n"` with the `"` on the cut line) was not seen as crossing, and the reversed name/value pair's name lies past its match. `_crossing_end` now takes the furthest group end (`match.regs`) and counts a span ending at the cut.
- Minor 4 (name rules): `pins` and `tokens` are not depluralised; `tokens` is secret only after access, refresh, api, auth, bearer, session or id. `totp` is a secret word, and `code` also follows fa (2fa), oauth, authorization, login, reset and time (one_time). The pair rule applies only inside a list whose every element is a 2-item list, so `{"argv": ["passwd", "root"]}` and `["pass", "init"]` show. In text, a value-first pair (`{"value": …, "name": "DB_PASSWORD"}`, YAML `- value:` then `name:`) is hidden. Accepted, as the review allows: a form field's label under `{"name": "password", "value": "Enter your password"}` is hidden, and Show hidden values reads it.
- Rows: 140 MUST_HIDE, 90 MUST_SHOW, 38 STRUCTURED. Each of 25 mutations turns its test red. Redaction CPU is 0.39-0.45 s per MB, as in round 9.
- Verified 2026-12-21 on fix/console-ux-E-chrome (parent 93dbcc84d0): the approval and MCP suites at -n 3 gave 2745 passed and 11 failed, all 11 failing on base 1337708e6d too. 88 affected files at -n 3 gave 5476 passed and 38 failed: 37 base reds, plus 1 tools-inspector load flake that passes alone. Both size ratchets and the timer inventory pass serially (265). ruff F, ruff_gate, the markup census and preflight pass.

Security re-review round 11 (2026-12-21, review of 872e25fd5b: 1 Major, 4 Minor).
- Major 1 (a YAML block body hid lines a shell runs): following the reviewer's decision, an unquoted block-scalar body (`|`, `|-`, `>` and friends) is hidden only when the write's file name marks it as config (`is_config_path`). Anywhere else (a script, a `[section]` with no such name, Details or the target with no path) its lines show. `_redact_spans` and `_literal_span` take the file-name flag apart from the section-derived one, and windows keep it. Quoted multi-line values keep the round-10 rule. MUST_SHOW: the install.sh `|` and `|-` marker repros, `reboot`, a `/9j/` body and a `[core]` section. MUST_HIDE: the same bodies in app.yaml/settings.toml. The four path-less block rows that flipped now carry app.yaml, and each also has a notes.txt MUST_SHOW row. The block window test now runs as a config file.
- Minor 2 (a far closing quote read the whole argument on the UI thread): the read on to a close is capped at 64K (`_READ_ON_CHARS`). A close past the cap is taken as being at the cut (a closing quote is appended at the cap), so a secret-named value is hidden from its opener to the cut under the usual Rule B. The summary of `x = """` + 1 MB + `"""` stays under the CPU bound (0.1 s). New far-close summary and preview cases (3000 base64 lines) stay hidden.
- Minor 3 (public-key prefix): only a value whose every line fullmatches one whole public-key line (type, `AAAA…` body, optional comment) is exempt. The four repros are hidden. One structured row was fixed to a real key body: its `AAAA` alone was no key.
- Minor 4 (stale Details label): `_paint_details_loading` sets the label from the row's reveal and disables Previous, Next and Show hidden values while a page loads. If one of them has focus, focus moves to the Details page first. Round 10's test now expects focus on the page. A new test covers the label after a row switch, a press while loading, and focus after the disable.
- Minor 5: `code` follows `2fa` and `onetime` (also `one_time`, read as the two words before it), not bare `time`, so `time_code` shows. The summary renders the redaction's ellipsis as a real `…` (only that escape is undone; other non-ASCII stays escaped). Accepted as the review allows: a value after `val`, `local`, `connect(` or `os.environ[...]` is not at the start of its line, so a multi-line value there stays visible. Nothing changed for it.
Security re-review round 12 (2026-12-21, review of c838e7948b: 2 Major, 3 Minor). Both Majors had round 10's root cause, so this round adopts Rule C, written in the redaction module's docstring beside Rules A and B. A hidden span may cross a line break only where the text's own language makes the next line part of a value: (i) a quote opened on the key's line is still open (round-10 lead and encoded-lines rule, any file); (ii) a YAML block scalar, only in a file named .yaml/.yml; (iii) a JSON next-line value (`ndq`), only in .json/.jsonc/.json5; (iv) a BEGIN..END block whose body decodes to exactly a key. Everything else that would cross a line shows.
- Audit of every construct in `_redact_spans`, `_literal_span` and `_block_body` that could hide across a line break:
  - `tq`/`tsq`/`mdq` and the 64K read-on tail: clause (i).
  - `block` via `_block_body`: clause (ii).
  - `ndq`: clause (iii).
  - Verified key blocks, PGP included: clause (iv).
  - Two crossings had no clause. Both now show. A `bearer|basic\s+` token whose whitespace held a line break hid the next line (`echo basic` then a command); token matches that cross a break are dropped in span mode. The entire-URL reading let urlsplit drop line breaks (`https://h/?token=a` then `reboot` hid `reboot`); span mode now reads a text as one URL only when it is one line (`_is_one_url`).
  - Single-line by construction: `dq`, `sq`, `bare`, URL userinfo, `curl -u`, the name/value pairs (only their value group is hidden), unverified key-block markers, runs and tails, and `_extend_to_token_end`. `_merge` only joins spans that overlap or touch, so it cannot create a crossing.
- Major 1: `ndq` is hidden in a JSON file only. The install.sh and run.sh repros are MUST_SHOW, with app.json twins MUST_HIDE. The two old path-less `ndq` rows now carry app.json/app.jsonc, each with a notes.txt MUST_SHOW twin.
- Major 2: the block flag is the file's language, not `is_config_path`, so .env, .envrc, .env.sh, .env.local, rc.conf and makepkg.conf bodies show. settings.toml's block row moved to MUST_SHOW, with a TOML `"""` MUST_HIDE twin (clause i). `is_config_path` now sets only the single-line config reading: a `key = value` line is a value, not code, so the bare value must end its line and the code-reference check is skipped. Checking that use found a runnable single-line hide in any file: `NAME= cmd` (space after `=`, none before) runs `cmd` in a shell, quoted or not, and the value was hidden. It now always shows.
- Minor 3: `_is_public_key` accepts authorized_keys options, by sshd's own option names only (`no-pty,command="…"`, `from="…"`; another first word, as in `hunter2 ssh-ed25519 AAAA…`, is no key), `*-cert-v01@openssh.com` types, `#` comment and blank lines, and RFC 4716 blocks with an `AAAA` body, provided there is at least one key. An exempt line shows whole, `command="…"` included. The round-11 prefix-only and key-then-hunter2 rows stay hidden, and so do a comment alone and an SSH2 block with no key body.
- Minor 4: a page load remembers the Details button that had focus and moves focus to the page. Once the page paints, focus goes back to that button, or to Close if it is now disabled, unless the user moved focus elsewhere meanwhile.
- Minor 5: `redact_for_review` takes `path` (replacing `config`) and passes it only to the `content` member, the argument `_write_preview` writes. Any other argument is read as text with no file name. `redact_text_spans` also takes `path`. Details, the summary and the preview pass the argument's path.
- Accepted ceiling (clause iv): a crafted key whose base64 line is a 64-character path to an executable the attacker already placed would hide that line. This is recorded in the module docstring and in a `ponytail:` comment at `_key_body_spans`.
Security re-review round 13 (2026-12-21, review of b3a5bd196c: 1 Major, 3 Minor).
- Major 1 (Rule C (i) assumed the quote was open): following the reviewer's decision, quote parity is not tracked. Clause (i) applies only when the written file's name is in a data language, `_DATA_SUFFIXES` (.py, .toml, .yaml/.yml, .json/.jsonc/.json5, .ini, .cfg, .properties). .conf and .env* stay out, because shells source them. Elsewhere (a script, Details or the summary with no path, windowed text) a multi-line quoted value shows, even a real base64 secret; a verified key block still hides under clause (iv). Both repros (`DESCRIPTION="…` then `password="`, and `NOTE="…` then `password = """`) are MUST_SHOW in deploy.sh, with a None path and with the default plain and app.env names, with MUST_HIDE twins in deploy.py and settings.toml. The four MUST_HIDE rows and four window/read-on tests that relied on clause (i) with no data-language name now carry .py or .toml; each row has a run.sh or path-less MUST_SHOW twin.
- Minor 2: `NAME= cmd` shows only outside the data-language set (`language is None`). It still shows in .env*, rc.conf, text with no path, and a path-less `[section]`. `password= letmein` is hidden in app.ini, app.properties, settings.toml and setup.cfg.
- Minor 3: when the pressed Details button is disabled after a paint, focus goes to the other page button (Previous on the last page) and to Close only when both are disabled. The paging test now expects Previous, and a new test covers the Close fallback (a one-page row whose values button is off).
- Minor 4: `#` comment and blank lines may sit between keys only when the value's own key names SSH keys (`_names_ssh`: ssh, pubkey, public_key, authorized_keys, known_hosts). The name reaches the check through `redact_for_review` (mapping key, list items, a pair's first item) and through `redact_args` (the flag, or an inline key). `{"password": "# hunter2\nssh-ed25519 …"}` is hidden; `ssh_keys` and nested `public_key`/`authorized_keys`/`pubkey` values with comments show. The "written path is authorized_keys or known_hosts" half is not wired: in text, a value holding comment lines spans lines, and a comment line is not base64-shaped, so clause (i) never hides it. A single-line value has no comment lines to drop, so a path flag could not change any result. known_hosts lines (hostname first) are still not public-key lines, as before.
Security re-review round 14 (2026-12-22, review of 413083f636: 1 Major, 1 Minor). The round-13 claim about the authorized_keys path held.
- Major 1 (data files embed shell): the reviewer ran each case, and the marker ran every time: a GitHub Actions `run: |` block holding `DESC="…` then `password="`; a `password: |` block nested in a run block (clause ii); a cargo-make `script = '''…'''`; `os.system("""…""")` in build.py; install.py (and `X.PY`, `x.sh.py`) with an sh shebang; and a hidden `return` in guard.py that skipped a visible `raise`. As the reviewer decided, Rule C now has two clauses: (a) a JSON value on the line after its key (`ndq`), in .json/.jsonc/.json5 only, since a JSON string holds no raw line break; (b) a BEGIN..END block that decodes to exactly a key (same ceiling). Every other hidden span is single-line. The round-13 `NAME= cmd` data exemption is dropped for the same reason (`password= reboot` in a run block, or in a .py with a shebang), so the command shows in every file.
- Deleted (they served only the dropped clauses):
  - the multi-line `tq`/`tsq` lookaheads (now single-line, consumed, and bounded at 1024);
  - the `mdq` alternative (the single-line `dq` bound went from 256 to 1024, so a 257-1024 character one-line value that `mdq` hid stays hidden; a corpus row pins it);
  - the `block` alternative and `_block_body`;
  - `_DATA_SUFFIXES`, `_LANGUAGES` and `_file_language` (replaced by `_JSON_SUFFIXES` and `_is_json_path`; the `language` parameter became `in_json`);
  - the 64K read-on to a far triple quote and `_READ_ON_CHARS`;
  - the window guard that read any long text containing `"""` or `'''` in one pass;
  - the flush-line rule for window cuts, which only kept a cut out of a YAML block. A cut may now land on an indented line; two new windowed tests (an indented JSON next-line value, an indented k8s name/value pair) check that.
  - Tests that went with them: the read-on test and its helper. The one-pass triple-quote test now checks the text is read in windows and its lines show; the language window test keeps its JSON case, flush and indented.
- Docstring: Rule C is rewritten as (a) and (b), with why the language clauses were dropped. Rule B's accepted ceiling is recorded: a single token used as a command name is hidden (npm `"scripts": {"token": "reboot"}`, or the same value in the `ndq` form), and Details' Show hidden values reads it. No code changed for it.
- Corpus: every reviewer repro is MUST_SHOW under its own file name, plus `password= reboot` in a ci.yml run block and in an sh-shebang install.py. Every row that relied on clause (i) or (ii), and the four `password= letmein` data rows, moved to MUST_SHOW, merged into their existing twins (a row may now name several files). Single-line YAML, TOML, Python triple-quoted and k8s values are MUST_HIDE under their own file names.
- Minor 2: `_names_ssh` is true only when the name's last word is key, keys, pubkey or pubkeys, or it ends in known_hosts, and no other word is one of Rule A's: in `_SECRET_WORDS`, ending in a `_SECRET_WORD_ENDINGS` entry, or a `_KEY_QUALIFIERS` word other than `ssh`. So `ssh_password`, `ssh_private_key`, `ssh_token`, `ssh_passphrase`, `ssh_secret_key` and `--ssh-password` lose the comment-line allowance. Using the key qualifiers is stricter than the listed examples: a `deploy_keys` or `ssh_api_key` value with a comment line is now hidden whole, while a value of only key lines still shows under any name. The STRUCTURED row's `ssh_deploy_key` became `authorized_keys`.
- Verified on fix/console-ux-E-chrome, 2026-12-22. Tests first: 30 expected reds on the round-13 code. Then 20 of 20 mutations red: multi-line dq, tq and tsq; a restored YAML-block hide; the one-pass guard; the dq 1024 bound; `NAME=` exempt in config files; JSON-only `ndq` and `.jsonc`; and each part of `_names_ssh` (other words, key qualifiers, secret words, endings, last word, each of key/keys/pubkey/pubkeys, known_hosts, the `ssh` exception). CPU re-time, best of three, at load about 25: 0.23-0.52 s/MB on every input (round 13: 0.22-0.58), 1 MB to 2 MB linear, and the capped summary read of a megabyte between triple quotes fell from 29 ms to 5 ms. The reviewer's repro files run through the span pass, preview, Details and summary under their own names (and upper case, and x.sh.py) show every marker line and `return`.
Security re-review round 15 (2026-12-22, review of 496350583e: 3 Major, one gap: a quoted value was hidden unless it held `$(`, `${` or a backtick).
- Root fix, one choke point (Rule B): quoted or not, a text span is hidden only when its value fullmatches `_INERT_RE`, one inert token. `_literal_span` applies it to every kind (`dq`, `sq`, `tq`, `tsq`, `ndq`, `bare`) of the assignment pattern and of both name/value pair patterns, and to URL userinfo and curl's `-u` (`kind is None`). The quoted `_RUNS_RE` branch and the `_ENCODED_LINE_RE` check for `ndq` are gone (`_RUNS_RE` stays for structured `redact_for_review`), and so is `_is_public_key` in `_literal_span`, as a public-key line always holds a space.
- The same gap was found outside the brief and closed with the same predicate: URL userinfo `https://u:x;reboot;@h` and the URL stage's query and fragment values (`?token=x;reboot`, `$(reboot)`, `|sh`, `#access_token=x;reboot`) hid shell code; a URL is now rewritten only when, with its `&` separators removed, it is inert and its netloc holds no `&`. A token word (`x=basic /abs/marker…` ran the marker), and an unverified key block's runs and short last line (`/tmp/aaaa…`), pass it too. The BEGIN marker accepted any label, so `x=-----BEGIN REBOOT PRIVATE KEY` hid `REBOOT`, which bash runs (as `reboot` on a case-insensitive disk), even over a verified body; `_KEY_BEGIN_RE` now reads only the real labels (OpenSSL's PEM strings, OpenSSH, PGP), none of which names a standard command.
- Construct list. Through the predicate: assignment `dq`, `sq`, `tq`, `tsq`, `ndq`, `bare`; name-first pair `dq`, `sq`, `bare`; value-first pair `dq`, `sq`, `bare`; URL userinfo; curl `-u`/`--user`; URL query and fragment values; token words (the last word of each match); unverified key-block runs and tails. Exempt: a verified key block (Rule C b); the BEGIN and END markers of an unverified block (fixed text, label allowlisted); `_extend_to_token_end` (it only adds `[A-Za-z0-9_-]` to a token that passed).
- M2 (NEL): `_INERT_RE` already used `\s`, so it refuses NEL, LS, PS, VT, FF and the Unicode spaces (a unit test pins each). Every quoted single-line class (6 `"` and 5 `'` classes over the three patterns) also stops at `\x85`, `\u2028` and `\u2029`, as do `_LINE_BREAK_RE` (token filter, `_is_one_url`) and `_VALUE_END_RE` (config line end).
- Closures: a leading `!` was already refused by `_INERT_RE` (now pinned: git `[alias]` `token = !reboot` and `"!reboot"`, `TOKEN="!reboot"`, curl `-u !reboot:x`). Nothing on an `alias` command is hidden: `_ALIAS_RE` spans from `alias` (at a line start or after `;`, `&`, `|`, `(`, `{`, a backtick, `command`/`builtin`/`then`/`do`/`else` or a `\`) to the end of its line (a quoted body may hold `;`), a superset of "first word is alias" that also covers `true; alias pwd=…`, `\alias` and a quoted body holding `;`.
- Docstring: Rule B rewritten, with ceilings (i) a single token used as a command name (npm `"token": "reboot"`, a key's short last line, a name given by `eval` or a function), (ii) a hidden token glued onto a visible word (`/abs/dir/"password="x"`), (iii) the BEGIN-label case above, and the price: in the text view a passphrase with a space, `&` or `()`, a bearer token or unverified key line starting with `/`, and a URL's values past a `;`, `|` or `$(`, now show. A verified key block and a structured secret-named argument are still hidden whole.
- Corpus: every reviewer repro is MUST_SHOW under its own name (par1.sh, par2.sh, the env-prefix form, par3/par4.py, where the whole `; os.system("…")` call must stay visible, par5.yml, par6.toml, ci_NEL/LS/PS.yml, .gitconfig `askPass`, both .bashrc aliases, the package.json curl), the MCP `command` argument reaches `_display_target`, Details, the preview and the row summary through the MUST_SHOW harness and is a STRUCTURED row, and the outside-the-brief cases above are MUST_SHOW too. The 15 MUST_HIDE rows that held a space, `&` or `()` (quoted passphrases and the `ssh-rsa hunter2` / `# hunter2` lookalikes of rounds 11-13), and the app.json `"/abs/path/marker"` next-line row, moved to MUST_SHOW with a one-line why. Single-token quoted secrets stay MUST_HIDE (`password="hunter2"` and `api_key='sk-…'` in plain, config, .sh and .py files, URL userinfo and query), and so does a token inside a NEL/LS/PS-broken quote (`password="\x85token=abc123\x85"`). Counts: 142 MUST_HIDE, 202 MUST_SHOW, 51 STRUCTURED (round 14: 148, 145, 50). STRUCTURED rows are unchanged; Rule A still hides `{"password": "ssh-rsa hunter2"}` whole.
- Fixtures: the `private_keys` PKCS#8 key is drawn until no line starts with `/` where the corrupted-key tests split it (a line that does not verify and starts with `/` now shows). 1,200 generated keys (300 per kind) leaked no line: all four kinds verify. `S3cr3t&More` (test_approval_display_controls, test_approval_interaction) and `'hunter 2'` became single tokens, as those tests mean a secret that is hidden.
- Verified on fix/console-ux-E-chrome, 2026-12-22. Tests first: 65 reds on the round-14 module. The new rows that pass there are pins of what round 14 already did (`_INERT_RE`'s `\s`, a bare `!reboot`, the kept-hidden rows). 35 of 35 mutations red: the predicate removed per construct (assignment dq, sq, tq, tsq, ndq, bare; each pair pattern; userinfo; curl `-u`); the URL stage and its netloc `&` check; the token word; the key run and tail; the label allowlist; four alias parts (the check, line end, after a separator, `\alias`); `!`; `\s`; and NEL, LS and PS taken out of the `"` classes, the `'` classes, `_LINE_BREAK_RE` and `_VALUE_END_RE`, one at a time (12). The reviewer's ci_NEL/LS/PS rows have two independent guards (the dq predicate and the dq class stop) and go red only when both are removed. CPU re-time at load about 20: 0.24-0.51 s/MB on 14 inputs, within noise of round 14, and 1 MB to 2 MB is linear. Wide run (85 paths, -n 3): 7505 passed and 59 failed: the 47 known base reds, the two external_catalog flakes and the character-save UAT (all three pass alone), and 9 tests whose fixtures are above, now fixed (693 passed in those files and the redaction suites). Ratchets 265 passed; ruff F, ruff_gate, markup and preflight OK.
Security re-review round 16 (2026-12-22, review of 75274c1ce3: 3 Major, 2 Minor; the reviewer ran each Major's marker).
- M1 (the URL stage rewrote the command it showed): `_redact_url` no longer re-serializes. `_url_secret_spans` finds the userinfo and each query or fragment value that names or looks like a secret, where it is written, judged as `parse_qsl` reads it (tabs and line breaks dropped, `+`/`%xx` decoded), and `_mask` puts `***` at those offsets only. A nested URL that hides anything is masked whole, as the outer URL is never rebuilt. Span mode keeps only values that pass Rule B (`inert=True`), which makes the round-15 whole-URL `&`-stripping check redundant, so it is gone, and so is the branch that re-encoded an already hidden value as `%2A%2A%2A`. Because `redact_url`, `_redact_value` and `redact_args` share `_redact_url`, the virtual-CLI target line, Details argv, structured values and logs stop re-serializing too. `_redact_netloc`, `urlencode`, `urlunsplit` and `parse_qsl` are no longer used. `redact_args` still hides a whole argument holding `user:pass@` (`looks_like_secret_value`, unchanged).
- M2: `_INERT_RE`'s lookahead is `(?![$/!~]|\.{1,2}/|[A-Za-z]:/)`, refusing `../`, any leading `~` (`~root/`, `~+/`) and a drive path. The brief's backslash branches are left out because m2 drops `\` from the class, so no inert token can hold one (`..\..\x.exe` and `c:\x.exe` still show, pinned). Every word of a token match must be inert. A short last line after a run, in a block that does not verify, is hidden only if it holds no `/` (the reviewer's `pipe/marker` is a relative path that ran, and the line is only a guess); runs keep hiding a relative `dir/file`, which the docstring records under ceiling (i).
- M3: `_ALIAS_RE` is deleted. Position rule: a key in `_COMMAND_SECRETS` is hidden only when `_STATEMENT_LEAD_RE` finds its statement's start within 256 characters before it. Anchors are a line start (unless the line before ends in `\`), or an unescaped `;`, `&`, `|` or `(`; then `{`/`[` words, `NAME=x ` prefixes, and `export`, `local`, `declare`, `readonly` or `typeset` with options, then the key's own quote. The rule applies to the assignment pattern only, since a name/value pair is no statement. The brief's `)` and backtick anchors are left out: bash ran `$(echo alias) pwd=…` and `` `echo alias` pwd=… ``, which they would have hidden, and also `alias x=\; pwd=…`, `alias x={ pwd=…` and `alias \` followed by a `pwd=…` line. So `case a in a) pwd=x` and a backtick-opened `pwd=x` show. A window cut never lands after a line ending in `\`.
- Command-name words (22): `is_secret_name` over every executable on this Mac gave pwd (/bin); passwd, kpasswd, ldappasswd (/usr/bin); firmwarepasswd, htpasswd, slappasswd, unsetpassword (/usr/sbin). Common Linux packages add pass (password-store), gpasswd, chpasswd, chgpasswd (shadow), mkpasswd (whois), makepasswd, smbpasswd (samba), vncpasswd and tigervncpasswd (TigerVNC), lppasswd (cups), yppasswd (NIS), mosquitto_passwd, wpa_passphrase (wpa_supplicant) and systemd-ask-password (systemd). Of the bash builtins, only pwd is a secret name.
- m1: deleting `_ALIAS_RE` hides `alias db='mysql --password=hunter2'`, `alias gh='GITHUB_TOKEN=abc123xyz gh'`, the `(alias prod) password:` prose and `echo "x; alias y"; DB_PASSWORD=hunter2` (MUST_HIDE). m2: `'`, `"` and `\` left `_INERT_RE`'s class, so desync.sh's `'x"'` shows. `password=hunter2\` moved to MUST_SHOW (a backslash escapes what follows it).
- The statement search reads only the key's own line, and at most 256 characters back. A match holds no line break, and lookbehind still sees the `\` before the line. Searching the full 256-character window cost 0.95 s/MB on `pwd=x` lines; bounding it to the line brought that down to 0.35.
- Docstring: Rule B is rewritten. It now covers the predicate (quotes, backslash, `../`, `~`, drive paths), per-value URL masking, the short-last-line rule and the position rule. Ceiling (i) gains a relative `dir/file` (base64 holds `/`) and `alias password='reboot'` (it runs only when someone types `password`). The price list now includes values with a quote or backslash, and a command-named key off its statement's start (a JSON key after a comma, YAML `- pwd:`, `case a in a) pwd=x`).
- Corpus (MUST_HIDE 142 -> 168, MUST_SHOW 202 -> 283, STRUCTURED 51 -> 55):
  - Each repro is MUST_SHOW under its own file name: url.sh and url2.sh (MUST_HIDE, exact in-place output), gitconfig (`_REL` and `C:/` askPass), tok.sh, tail.sh, desync.sh, the 14 alias_forms.txt forms (in alias_forms.txt with the relative marker, and in .bashrc with `reboot`), `alias <word>=reboot` for each of the 22 words, and the bash-verified bypasses.
  - The MCP `command` and `url` arguments of url.sh and url2.sh are STRUCTURED rows.
  - The position rows (a line start, `;`, `&`, `|`, `(`, `{`, `[`, env prefixes, each declaration word, options, the key's quote, the pair exemption, and `alias password=hunter2`) are MUST_HIDE.
  - Moved to MUST_SHOW: `password=hunter2\`, `case a in a) pwd=…` and a backtick-opened `pwd=…`.
  - The `%2A%2A%2A` expectations in five test files are now `***` where the value stands. A captured nested URL is masked whole, and the target line escapes a kept line break.
  - The `private_keys` PKCS#8 fixture also avoids `/` in the short lines the corrupted-key tests make; 200 fresh fixtures x 7 key tests gave no failure.
- Verified on fix/console-ux-E-chrome, 2026-12-22.
  - Tests first: 93 reds on the round-15 module. The rows that pass there pin what round 15 already did: the position MUST_HIDE rows, since round 15 hid every non-alias `pwd=`.
  - Mutations: 63 of 64 red:
    - each `_INERT_RE` lookahead branch (`/`, `~`, `../`, drive) and each quote character;
    - each position anchor (line start, LF and CRLF continuation, the escaped anchor, `;`, `&`, `|`, `(`, `{`, `[`), the env prefix, each declaration word, options, the key quote, the 256 window, the line bound, the assignment-only scope, and `)`/backtick added as anchors;
    - each of the 22 words;
    - the token check, the tail `/` rule, and the continued-line window cut;
    - per-value URL masking (the inert filter, offsets, userinfo, fragment, nested URLs, the decoded key, the kept edge), and re-serialization put back into `redact_url` and the span stage.
  - The one survivor, the token check reduced to the last word, is equivalent: the only two-word token pattern starts with `bearer` or `basic`.
  - CPU: 0.15-0.52 s/MB (round 15: 0.16-0.69), linear at 2 MB.
  - The affected files (86) gave 7636 passed and 47 failed. Of the 47, 45 are known base reds and 2 are the `external_catalog_worker_ownership` load flakes, which pass alone.
  - Ratchets 265 passed. ruff F, ruff_gate, the markup check and preflight pass.
Security re-review round 17 (2026-12-22, review of dc8a660e49: 1 Major, 4 Minor; the reviewer confirmed the round-16 fixes, URL masking against its edge cases, the equivalent mutant and the position rule's other forms).
- M1 (a redirect looked like a statement start): both statement regexes take `(?<![\\<>])` before `;`, `&`, `|` and `(`, so the `|` in `>|` and the `&` in `>&`, `2>&1` and `<&0` start nothing. bash 5.2 (Debian, in Docker, no network) defined `pwd` for `alias >|x=1 pwd=…`, `alias >& x=1 pwd=…`, `alias 1>|x=1 pwd=…`, `alias 2>&1 pwd=…`, `alias <&0 pwd=…` and `alias x=1 &>/dev/null pwd=…`, and all of these are MUST_SHOW rows. `2>&x=1` and `<&x=1` are ambiguous redirects that bash refuses; they are pinned as MUST_SHOW too. Deviation: `|&` is a pipe (the bash manual's shorthand for `2>&1 |`), so a statement does start after it. bash 5.2 and zsh both left `pwd` undefined for `alias x=1 |& pwd=…`, so that row is MUST_HIDE, not MUST_SHOW.
- m1: in `redact_args`, `user:pass@` hid the whole argv element, and git ran the `--upload-pack` marker beside one. `_USERINFO_RE` (now named, with an `info` group) masks only an inert userinfo, in place. `_redact_value(..., inert=True)` is used for argv: there the userinfo pattern no longer hides an element whole, a URL is masked in place keeping only inert values, and a URL that does not parse shows. Each of the three `redact_args` sites passes it. Not changed: a token shape (`ghp_…`, `sk-…`) or a PEM header inside an argv element still hides the element whole (closed in round 17b, below).
- m2: `_url_secret_spans` reads the URL with tabs and line breaks dropped, as urlsplit does, then maps each span back to the raw string. Tabs, CRs and LFs in the scheme, netloc and query are pinned (the MCP hub's Base URL line calls `redact_url`). The inert check reads the raw text, so a span holding one of them shows in span mode.
- m3: `_STATEMENT_BODY` accepts a chain of the fixed words `then`, `do`, `else`, `elif`, `if`, `while`, `until`, `!` and `time` (with `-p`), mixed with `{`/`[`, before the env prefixes and declaration words. bash 5.2 ran `then`, `if`, `time`, `time -p` and `!` as assignments. `_starts_statement` holds the line logic. A line continues only after an odd run of `\` (counted over at most 256 characters, CRLF aware); bash 5.2 ended the line after `echo a\\`. A continued line uses `_STATEMENT_MID_RE`, which has no `^`. Two cases still show, and both are documented in the price list and pinned: a line after a comment that ends in `\` (`# C:\dir\`), and a line after a lone CR.
- m4: `_COMMAND_SECRETS` adds `jwt`, `totp`, `otp` and `bearer`. The docstring calls the list closed, and states ceiling (i) as any secret word that is a command on the user's PATH but not in the list (`alias jwt=reboot` hid until this round). `alias <word>=reboot` rows were added for the four words.
- Docstring: Rule B now covers URL reading, argv userinfo, the redirect exclusion, the reserved words, the closed list and ceiling (i). The price list gains the comment `\` line and the CR-only line end. The corpus docstring and the User Guide are updated to match.
- Corpus (MUST_HIDE 168 -> 183, MUST_SHOW 283 -> 299, STRUCTURED 55 -> 57):
  - MUST_HIDE: the nine reserved words, `time -p`, `then { pwd=…; }`, even `\\` runs (LF and CRLF), an anchor on a continued line, and `|&`.
  - MUST_SHOW: the redirect forms, `timex`, an odd run of three, the two documented price cases, and `alias jwt|totp|otp|bearer=reboot`.
  - STRUCTURED: the `--upload-pack` argv element, inert (masked) and not inert (shown).
  - Unit tests: nine tab/CR/LF URL cases, and argv userinfo through `redact_args` and both `_display_target` forms (the `mcp` Parameters preview and `virtual_cli`).
- Verified on fix/console-ux-E-chrome, 2026-12-22.
  - Tests first: 26 reds on the round-16 module. The rows that pass there pin forms round 16 already got right (`2>&1`, `<&0`, `&>`, `|&`, six URL cases).
  - Mutations: 37 of 38 red:
    - each lookbehind character (`\`, `<`, `>`) and each of the nine reserved words;
    - `time -p`, and words mixed with `{`;
    - the continuation rules: the odd-run count (any run, never), the CRLF end, the 256 bound, MID made LEAD, MID never matching;
    - the four new words;
    - argv: no pre-mask, a pre-mask without the inert check, userinfo hiding whole, URL not inert, ValueError hiding, each of the three `redact_args` sites, inert not passed to the spans;
    - URL: reading the raw string, no remap, a remap off by one at the end, the inert check on the cleaned text.
  - The survivor, searching from the 256 window rather than the line start, is equivalent; the bound only buys speed (round 16: 0.95 -> 0.35 s/MB).
  - CPU: the redirect and reserved-word floods take 0.26-0.42 s/MB and the `;pwd=x` flood 1.89 (round 16: 2.02), linear at 2 MB.
  - The affected files gave 7678 passed and 48 failed: 45 known base reds, plus 3 flakes. Two are the `external_catalog_worker_ownership` flakes, which pass alone. The third, `test_approval_row_information_budget::test_the_longest_decision_label_paints_on_one_line`, is a paint-timing flake: alone it failed 2 of 5 runs on this module and 3 of 5 on the round-16 module.
  - Ratchets 265 passed. ruff F, ruff_gate, the markup check and preflight pass.
Round 17b (2026-12-22, the open sibling of m1, at the coordinator's request; separate commit). A token shape or a PEM header inside an argv element hid the whole element, so `--upload-pack=/abs/marker #ghp_<36>` hid the marker.
- An argv element (`_redact_value(..., inert=True)`, which all three `redact_args` sites use) is never hidden whole for what it contains. Each token is masked through `_mask` where it stands, and only when it passes Rule B and C. The filter lives in the new `_token_spans`, which span mode now calls too, so text and argv share one check. A key block is masked only when it decodes (Rule C b: `_key_block_spans(..., verified_only=True)`). An unverified header, and the rest of the element, show. Structured Rule A is unchanged: a secret-named flag or inline key still hides its value whole.
- Changed expectations: no existing test pinned the whole-element hide; 1368 tests across the redaction users passed unchanged.
- New tests:
  - STRUCTURED rows put one token of each family (GitHub, OpenAI, Slack, AWS, JWT, Google) in a `--upload-pack` element, where it is masked in place, and as a lone element, where it is still masked.
  - A PEM-header row: span mode hides the fixed-shape marker, while Details' argv shows it. `test_structured` takes an optional third item for what Details shows.
  - The unit tests cover: a token next to `;reboot`, a line break or `$( )`; `basic /abs/…` (not inert, shows); a `Bearer` line break; a token glued to `/` (ceiling (ii), as in text); and a decoding key of each kind (masked in place) against a corrupted one (shown).
- Corpus: STRUCTURED 57 -> 70 (MUST_HIDE 183 and MUST_SHOW 299 unchanged).
- Verified on fix/console-ux-E-chrome, 2026-12-22.
  - Tests first: 12 reds on the round-17 module (the six in-element token rows, the PEM-header row and the five argv unit tests). The six lone-token rows pass there, as pins.
  - Mutations: 12 of 12 red:
    - masking whole instead of in place;
    - argv tokens without the Rule B/C filter;
    - no tokens, no key blocks, or unverified key blocks in argv;
    - `verified_only` ignored;
    - no `_merge` (a key then a token leaked the token);
    - each of the three `redact_args` sites;
    - the shared filter's inert check and line-break check, in span mode.
  - CPU: 20k argv elements take 0.05-0.16 s (round 17: 0.03-0.10), a 1 MB token-flood element 0.11 s (0.21 s at 2 MB), and span mode is unchanged at 0.24 s/MB.
  - The affected files gave 7696 passed and 47 failed: 45 known base reds and the two `external_catalog_worker_ownership` load flakes, which pass alone.
  - Ratchets 265 passed. ruff F, ruff_gate, the markup check and preflight pass.
Round 18 (2026-12-22, the round-17/17b review of 081c696c8a: 2 Major, 3 Minor, a nit; one commit).
- M1: an odd run of 257 or more `\` counted as even, because the 256-character slice was full (bash continued the line and ran ` pwd=…`). A run that fills the slice now reads as continued, toward showing; 256 and 258 show too (price list).
- M2: a `Bearer`/`basic` span hid a whole `NAME=/abs/path` word, and git ran `GIT_SSH`, as did the `alias basic x=…` alias.
  - (a) The value is an RFC 6750 b64token: `=` only as padding, and the token ends its word. Without the end rule, a 16-character name with a digit still took `NAME=`.
  - (b) `_INERT_RE` refuses `$ / ! ~ ./ ../ X:/` right after any `=` in a word, as at its start.
- m1: span-mode userinfo masks only `info`, so the scheme (`evil://`, which picks `git-remote-evil`) shows. curl's `-u` and the new header pattern use the same `info` kind.
- m2: an argv element reads as text does (`redact_text_spans(..., argv=True)`, masked in place), replacing round 17b's `_redact_value(..., inert=True)` branch, which is gone with `_redact_url`'s `inert`.
  - Rule A stays: a secret flag's value, and a secret-named `key=value`, whose public key is read without its name.
  - New: the part after the first `:` of the element after `-u`/`--user`, when inert, and a glued `-pX` when argv[0]'s basename is mysql, mysqldump, mariadb or mysqladmin. Its value is glued on, so it arms no secret flag: `-pSECRET123 db` hid `db`.
  - A new `_SPAN_PATTERNS` row hides an `Authorization:` header's credential after `bearer`, `basic` or `token`. The free-text b64token pattern stays `bearer|basic`, so prose after "token" is not read.
  - `redact_for_review` reads a non-secret `argv` list through `redact_args` (`is_secret_name`, `limit`, a cut with an ellipsis), so the review reading, the summary, Details and the target agree. The two consumer overrides in `approval_details.py` and `approval_presentation.py` are removed, and `test_structured` lost its third item.
  - Ceilings: `-u` and `-p` count only as separate or glued elements of argv itself. A program named outside argv (`{"program": "mysql", "argv": ["-pX"]}`) and `docker login -p X` show.
- m3: a text that is one URL over lines is read as urlsplit reads it (`_url_over_lines`, windowed or not), so `https:\n//u:SECRET1@h/x` hides as `redact_url` does.
  - The review found 17b hid `&token=<TAB>pipe/marker` as `\t***`, and bash 5.2 ran the marker. `_url_secret_spans` therefore refuses a value with a dropped tab or line break between its `=` (or the userinfo start) and its end.
  - Deviation: `api_key=S<TAB>K` stays `***<TAB>K` in span mode. Hiding `K` would hide a command: bash ran `pipe/marker` from `&api_key=S<TAB>pipe/marker`. `redact_url`, which no shell reads, hides it whole. This is on the price list.
  - A query value ends at `#` (`access_token=X#frag` hid the fragment once argv read text).
- Nit: `function NAME`, `NAME ()` and `coproc` lead a statement. bash 5.2 set `$pwd` for each, and `alias function f { pwd=…` still shows.
- Changed expectations:
  - Four userinfo rows now keep their scheme (`postgres://***@…`, `https://***@github.com`, `https://***@h.example`).
  - The PEM-header STRUCTURED row now shows on both readings.
  - `test_approval_display_controls` patches `_key_block_spans` with `**kw`.
- Docs: the docstring Rule B (rounds 15 to 18, price list), the corpus docstring and the User Guide.
- Corpus: MUST_HIDE 183 -> 198, MUST_SHOW 299 -> 313, STRUCTURED 70 -> 83. Three unit tests cover argv on every surface, URLs over lines, and the `=` lead.
- Verified on fix/console-ux-E-chrome, 2026-12-22.
  - Tests first: 39 reds on the 17b sources. The rows that pass there are pins: 255 `\` (odd), 254 (even, hides), the JWT, the 40-hex `token` and padded `Basic` rows, `api_key=S<TAB>…`, `ssh -p2222` and `mysqlx`.
  - Mutations: 36 of 36 red. They cover the fill rule and its 254 boundary; the b64token class and its end; both forms of the `=` lead; the `info` span and its inert check; the argv text path, its verified-only keys and the public-key head; `-u` (off, not inert, `--user`); `-p` (off, any program, basename, not inert, no `continue`); the header pattern and its `token`; the review route (off, secret, limit, cut, `secret_name`); the URL pass (off, windowed, entire); the anchor and its `=` offset; the `#` cut; and each lead word. Three first survivors (the b64 class, the route's limit and its `secret_name`) got rows: `alias basic xxxxxxxxxxxxxxx1=reboot`, an `x token=` element at limit 20, and `--token-endpoint`.
  - CPU (best of 3, thread time):
    - Elements now run the span rules, so `redact_args` (Details, the target) over 20k argv elements takes 0.10-0.43 s (17b: 0.05-0.17 s). The review reading and the summary take 0.42-0.44 s, which is what 17b's `redact_for_review` list path cost (0.38-0.41 s).
    - A 1 MB token-flood element takes 0.25 s (0.50 s at 2 MB).
    - Span mode is unchanged within noise and linear at 2 MB for the bearer, header, `=`-lead, `\`-run and userinfo floods (0.24-0.42 s/MB). The `f() {` flood takes 0.42 (17b 0.36), a URL over lines 0.42 (17b 0.34), and one 1 MB URL over lines, windowed, 0.46 s.
  - The affected files gave 7740 passed and 48 failed: 45 known base reds and three flakes.
    - The two `external_catalog_worker_ownership` load flakes pass alone.
    - `test_the_longest_decision_label_paints_on_one_line` is the paint-timing flake on record. Alone it failed 2 of 17 runs on this code and 1 of 13 on HEAD's sources.
  - The eight redaction-user files on the final code gave 1316 passed and 1 failed. The failure was a `test_mcp_workbench` timing test at load 45-52, and a rerun of that file failed a different one. Each passes alone 3 of 3 and both were green in the wide run.
  - Ratchets 265 passed. ruff F, ruff_gate, the markup check and preflight pass.
Round 19 (2026-12-22, the round-18 review of 8dc003d9de: 4 Major, 4 Minor; one commit). Root decision: argv runs, so in argv a Rule A value also passes Rule B. A structured non-argv secret key (`{"password": "x y"}`) still hides whole.
- M1: a secret-named `key=value` argv element hid whole, script included (`sh -c "GH_TOKEN=abc; /abs/x"`). Its value now hides only when it is one inert word. Otherwise the element reads as text, and `GH_TOKEN=***; /abs/x` shows the command.
- M2: `-u`/`--user` hid the part after `:` for any program. GNU sed ran `sed -u s:.*:/x:e`, and `docker run -u 1000:1000` and `date -u +%H:%M` were over-hidden.
  - In argv it counts only for curl, meaning the program's basename without `.exe`.
  - In text it counts only inside a statement whose command word is curl (`_CURL_STATEMENT_RE`). That covers `sudo`, a `$ ` prompt, `NAME=x`, a backtick, quotes and `\` line ends. `_within` bisects the statement spans.
  - The password still passes `_INERT_RE`, so `curl -u admin:ab:/abs/x` shows.
- M3: the Authorization credential is an RFC 7235 token68 that ends its word, and `_INERT_RE` refuses a path lead after any `:`, as after `=`. `Authorization: token PATH=ab:/abs/bin` now shows, and `password: abc:def` still hides.
- M4: a secret flag armed the next element, program included (`env -uGH_TOKEN /abs/x`, `sudo -pToken`, `sshpass -pSECRET`). `_takes_secret` now arms nothing in these cases:
  - a glued `-xVALUE` (a one-letter first word, or one word whose remainder is secret, so `-token` and `-accessToken` still arm);
  - a flag with a no, skip, ask, prompt or stdin word;
  - mysql's bare `--password` (m4), which prompts.
  - A `--` flag is never glued. An armed value hides only when it is inert.
  - Ceiling (i) adds `--token reboot`.
- m1/m2: `redact_for_review` routes `argv`, `args` and `arguments` lists through `redact_args`. A `program` or `command` key beside the list names the program (`program=`).
- m3 (perf): the profile found no double parse. The cost was span mode on argv (the round-18 design) plus the literal and URL stages reading the same values.
  - The one-line parameters preview redacts with `limit=_PARAMETER_PREVIEW_BYTES`, the windowed cut the summary uses, so no secret across the cut shows.
  - The URL stage skips a URL with no `=` and no userinfo, or whose userinfo is already `***`, and it skips a value already hidden.
  - `_CURL_USER_RE` starts on its `-`.
  - The virtual-CLI and destination targets stay complete by design (`test_virtual_cli_targets_preserve_complete_captured_argv`), so they and Details still pay the full span-mode cost.
- Changed expectations (test_redaction.py):
  - `test_an_argv_element_reads_as_text_on_every_surface` now names curl as the program (argv[0], `program="curl"`, `{"program": "curl", ...}`), and a lone `["--user", "admin:S1"]` shows.
  - `test_a_public_key_shows_after_a_secret_flag_and_in_the_target`: `["--password", "ssh-rsa hunter2"]` now shows, because it is not one word. The flag loop uses `hunter2`.
- Docs: the docstring's Rule B and price list, the `redact_args` docstring, and the User Guide (curl scope, token68, the `:` lead, the argv flag rules, program/command).
- Corpus: MUST_HIDE 198 -> 209, MUST_SHOW 313 -> 325, STRUCTURED 83 -> 113. Every review repro is a MUST_SHOW or STRUCTURED row. `test_structured` also checks an argv row's MCP and virtual-CLI targets. There are new unit tests for the `:` lead, argv Rule B by both name rules, and the preview window.
- Verified on fix/console-ux-E-chrome, 2026-12-22.
  - Tests first: 44 reds on HEAD's sources (817 tests). The rows that pass there pin the perf changes: colon-less userinfo, a quoted `;` in a curl statement, `--` flags, other whitespace in a URL over lines.
  - Mutations: 43 of 43 red. Four first survivors got rows:
    - `_within`'s index guard: `date -u 1:2 && curl -u admin:S1 https://h`;
    - the double-quote alternative: `curl -d "a;b" -u admin:S1 https://h`;
    - glue on `--` flags: `ngrok --authtoken S1 --s3-secret-key S2 --p12-password S3`;
    - `_INNER_SPACE_RE`: form feed, NBSP and U+3000 in a URL over lines.
  - CPU (best of 3, thread time, load about 40-90 with a test run beside it), 1 MB URL-dense argv element, r18 -> r19 (17b `redact_args` 0.17-0.29 s):
    - One-line parameters preview: 0.58-0.92 -> 0.01 s (query, userinfo, plain URL).
    - `redact_args`: query 0.74 -> 0.65, userinfo 0.62 -> 0.52, plain 0.40 -> 0.29.
    - Virtual-CLI target: 0.80 -> 0.71, 0.75 -> 0.50, 0.49 -> 0.36.
    - Details: 0.81 -> 0.69, 0.69 -> 0.48, 0.62 -> 0.47.
    - The summary is 0.01 both ways.
    - Over 20k elements, `redact_args` takes 0.19-0.70 s (r18 0.21-0.89, 17b 0.10-0.35), and a 1 MB token flood 0.36 s (r18 0.43, 17b 0.19).
    - Span mode at 1 MB takes 0.33-0.61 s (r18 0.35-0.77); the userinfo flood fell from 0.75 to 0.50.
    - The virtual-CLI target and Details stay above 17b because argv runs the span rules (round 18's design), and that target is complete by design.
  - The affected files (round 18's 85 paths, the atomic-writes file and the three redaction files) gave 5868 passed and 41 failed: 37 known base reds and four UI timing failures at load 85-90.
    - The four failures are the corrupt-overrides and details-modal wiring tests, the inspector's test-unavailable retry, and the workbench's state column. Each passes alone 3 of 3.
    - Listing the redaction files beside `Tests/MCP` made pytest drop the rest of that directory (the task-15860 lesson). `Tests/MCP` then ran alone: 2778 passed and 14 failed, which is 11 known base reds and three timeout-floor tests that pass alone 3 of 3 (load 65).
  - Ratchets 265 passed. ruff F, ruff_gate, the markup check and preflight pass.
Round 20 (2026-12-22, the round-19 review of 33ee46199f: 1 Major, 2 Minor, 3 nits; one commit). Root decision: an inert word holds nothing a shell expands, so a value with `$`, `{`, `*`, `?` or `[` shows.
- M1: Rule B let brace expansion through. `{env,/abs/x}` was one inert word, and `/bin/sh -c '{env,/abs/x}'` ran on macOS (bash run as sh), through package.json's `"token"` script and `alias token=`.
  - `_INERT_RE` was checked against what bash, dash and zsh expand in an unquoted word. It now refuses:
    - `{` (brace expansion);
    - `*`, `?` and `[` (globs);
    - `$` anywhere: `env$IFS/abs/x` splits into `env /abs/x`, and `$$` and `$0` expand too;
    - a leading `=` (zsh `=cmd` expands to that command's path).
  - Extglob and zsh glob qualifiers need `(`, which was already refused, and so was `~` after `=` or `:`.
  - `,` and `}` stay allowed: a text value already ends at them, so a brace member is never hidden.
  - The `$` lead in `_INERT_LEAD` went away, since the class now refuses `$`.
- m1: `_CURL_STATEMENT_RE` ends the statement at `$(` or a backtick, inside double quotes too. It reads `$'...'` with its backslash escapes, so `curl $'a\'b'; sed -u ...` ends at the `;`. An unterminated `$'` ends the statement before it.
- m2: the curl statement's lead reads past the wrappers in `_WRAPPER_OPTIONS`: `sudo`, `env`, `xargs`, `exec`, `command` and `nohup`, each with the short options that take a value (clusters such as `-Eu root` too).
  - A long option without `=` takes the next word, toward showing.
  - A value word is never the command word, so `sudo -u curl sed -u s:a:b:` shows.
  - The command word may be quoted or `\`-escaped (`"curl"`, `'curl'`, `\curl`).
  - In argv, `_program_at` applies the same rule (options, their values, `NAME=x`). So `["sudo", "-u", "root", "curl", ...]` and `{"program": "env", "argv": ["curl", ...]}` read as curl, and `["sudo", "mysql", "-pX"]` as mysql. `-u` and `-p` count only after the program.
  - The password still passes `_INERT_RE`.
- Nits:
  - The hub's `Command ·` line (`mcp_servers_mode.py`) and its record listing (`mcp_workbench.py`) pass the local server's `command` as `program=`.
  - The program-key spoof (`{"program": "curl", "argv": ["sed", "-u", "{s:.*:,x}/tmp/marker:e", "f"]}`) is a STRUCTURED row and shows, because Rule B now refuses its `{` and `*`. The key is still believed over argv[0], and the docstring's ceiling (i) names that.
  - Perf: row building (`capture_approval_view` via `_build_approval_payload`) runs in `ConsoleInterruptRounds.request_mcp_approvals`, which is documented WORKER THREAD (the agent bridge's background thread). So the virtual-CLI target is never built on the UI thread. A realistic 64 KB `sh -c` argument (Python source, a shell script, URL-dense text) takes 25-38 ms for the virtual-CLI target and 6-7 ms for the windowed MCP target. Nothing was moved or truncated (`test_virtual_cli_targets_preserve_complete_captured_argv` holds).
- Changed expectations (the price):
  - Four round 4-5 MUST_HIDE rows now show and moved to MUST_SHOW: `DB_PASSWORD=Pa$$w0rd!`, `client_secret=abc{def}`, `auth_token: "abc$def"`, `{'token': a8$x}`.
  - `a$b` left the inert list of `test_an_inert_word_starts_no_path_after_an_equals_sign`.
  - `test_each_secret_span_runs_to_the_end_of_the_secret` (display controls) uses `Pa55w0rd!`.
  - In `test_captured_view_masks_deeply_nested_url_values[?]`, the remainder past the depth cap holds a `?`, so it shows; the `#` case still hides.
  - Also on the price list: curl's `-u` after another wrapper (`nice curl`) or a long wrapper option without `=` (`sudo --preserve-env curl`).
- Docs: the docstring's Rule B, ceiling (i) and price list; the User Guide (the expansions, the wrappers, the `$(` end, the program past wrappers, the hub).
- Corpus: MUST_HIDE 209 -> 225, MUST_SHOW 325 -> 351, STRUCTURED 113 -> 132.
  - Each review repro is a MUST_SHOW row on each surface: plain, config, `run.sh`, `package.json`, `alias.sh`.
  - Each wrapper is a MUST_HIDE row, and each wrapped non-curl program a MUST_SHOW row.
  - The argv wrappers and the spoof are STRUCTURED rows.
  - New unit tests cover `_INERT_RE`'s expansion refusal and the hub. New adversarial inputs cover wrappers, `$'` and `"$(`.
- Verified on fix/console-ux-E-chrome, 2026-12-22.
  - Tests first: 53 of 1031 are red on 33ee46199f's sources. The rows that pass there pin behaviour that already held: `[p]ipe/marker` and `=env` (the value already ended there), and the wrapped `sed` rows whose value word is `curl` (no wrapper was read yet).
  - Mutations: 32 of 32 red.
    - M1: re-allowing each of `{`, `*`, `?` and `[`, `$` back as round 19 allowed it, and the `=` start.
    - m1: `$(` and the backtick in double quotes; `$` back in the body class; `$'` read without escapes.
    - m2: each of the six wrappers; the quoted and the escaped command word. In text: the short value options, clusters and long options. In argv: short, cluster, long and long-with-`=` options, `NAME=x`, the start index with and without a program key, and the curl and mysql index.
    - Each hub caller.
    - One first survivor: `$'`'s close at the end of the text added nothing. Quotes pair, and it was timed equal at 7k and 14k repeats (0.003 and 0.005 s). It was removed rather than given a row.
  - CPU (thread time, best of 3, load about 80), span mode at 1 MB, r19 -> r20:
    - word 0.39 -> 0.40, `token=x` 0.68 -> 0.66, `curl -u` 0.54 -> 0.55;
    - a `sudo -u root curl` flood 0.48 -> 0.53, a URL query 0.75 -> 0.74, userinfo 0.58 -> 0.57, `f() {` 0.69 -> 0.77;
    - a 1 MB URL argv element 0.74 both ways, and 20k argv elements 0.20 -> 0.19;
    - the new adversarial inputs for `_CURL_STATEMENT_RE` take 0.001-0.027 s, linear from 1x to 4x.
  - Affected files (round 18's 85 paths, the atomic-writes file and `Tests/UI/test_mcp_servers_mode.py`): 7930 passed, 54 failed.
    - 48 of the failures are known base reds.
    - Six are timing failures at load 73-85, and each passes alone 3 of 3: the two control-plane timeout tests, the external catalog's custody pair, the corrupt-overrides wiring and the inspector's test-unavailable retry.
  - `Tests/MCP` alone: 2846 passed, 14 failed. 11 are known base reds, and three are timing failures (an unset `threading.Event` and `False is True`):
    - the client-catalog kill-retry test passes alone 4 of 4, on both this branch and 33ee46199f;
    - the control-plane lifecycle-deadline test fails alone 2 of 3 on 33ee46199f's sources too;
    - the control-plane timeout-seals test fails alone 1 of 3 here, and passed 3 of 3 alone in the wide run's re-check (it uses no redaction).
  - Ratchets 265 passed. ruff F, ruff_gate, the markup check and preflight (scratch HOME) pass. `/verify` was not run: the round forbids launching the app.
Round 21 (2026-12-22, the round-20 review of 72a3eb194a: 1 Major, 1 Minor, a nit; one commit).
- M1: `..` inside a word climbed from a directory that exists to any path. `Docs/../../.../marker` and `.git/../../.../marker` ran under `env -i /bin/sh -c`, yet hid as `"token": "***"`, `askPass = ***`, `Authorization: token ***`, argv `--token ***` and YAML `token: ***`.
  - `_INERT_RE` now takes `/` only as `/(?!\.\.)`, as the reviewer gave it, so no inert word holds `/..`.
  - A `/` or `.` alone still counts: `x/.y`, `a.b/c`, `a..b`, `x:..`, base64 with `/+=`, JWTs and `ghp_abc/def` still hide.
  - `x/...` now shows (the price).
  - Ceiling (i) now reads "a relative `dir/file` that never climbs".
- m1: GNU env's `-a`/`--argv0` and BSD env's `-L` and `-U` take a value, so env's letters are `uCSPaLU`.
  - The other tables were checked and are complete: sudo 1.9 (the macOS 1.9.17p2 man page, plus `-a`, `-c`, `-r`, `-t`), GNU and BSD xargs (`-E -I -J -L -n -P -R -S -s`, GNU `-a -d`), bash's `exec -a`, and `command` and `nohup` with none.
  - A bug of round 20's found on the way: a cluster's first value letter takes the rest of the cluster. So `env -uC` names `C` and takes no word, where round 20 read `-uC sed` as taking `sed` and hid sed's script. It is fixed in text (`_short_value`) and argv alike.
- Nit: `_WRAPPER_FLAGS` lists each wrapper's long options that take no word:
  - sudo 1.9: 18, `--preserve-env`'s optional `=list` included;
  - GNU env: 9, the optional-argument signal options included;
  - GNU xargs: 12, `--eof`, `--replace` and `--max-lines` included.
  - getopt takes a unique prefix, so a prefix of a listed option takes no word either (`sudo --back curl`). No value-taking name is a prefix of a listed one, and an ambiguous prefix runs nothing.
  - An unknown long option without `=` keeps round 20's rule (the next word is its value).
  - Rows in both directions: `sudo --preserve-env sed curl -u s:x:reboot:e` shows, and `sudo --login curl -u admin:S1 h` hides the password.
- Docs: the docstring's Rule B, its wrapper sentence, ceiling (i) and price list, and the User Guide (`/..`, how wrapper options are read).
- Corpus: MUST_HIDE 225 -> 240, MUST_SHOW 351 -> 373, STRUCTURED 132 -> 145. The repros are MUST_SHOW rows on their own surface plus plain and config, and one `/..` row each on plain, config, run.sh, Authorization, YAML, package.json and gitconfig, plus argv. MUST_HIDE pins base64 with `/`, a JWT (value and Authorization), `ghp_abc/def`, `x/.y`, `a.b/c`, `x:..` and `a..b`. There is a new unit test for `_INERT_RE` (`/..` refused, `.` and `/` alone allowed), and three new adversarial inputs.
- Verified on fix/console-ux-E-chrome, 2026-12-22.
  - Tests first: on 72a3eb194a's redaction.py, 40 of 1085 are red. The rows that pass there are the M1 pins (base64, JWTs, `x/.y` and the like, plus the plain-text `dotdot.txt` repro, which nothing hid), and the `--login-c` rows (a value-taking name, read as round 20 read it).
  - Mutations: 18 of 18 red. They covered:
    - M1: re-allowing `/..`; refusing `/` entirely (the base64 pins catch the over-fix); refusing only `/...`.
    - m1: dropping each of env's `a`, `L` and `U`; round 20's cluster rule, in text and in argv.
    - Nit: dropping sudo's `login` and `preserve-env`, env's `ignore-environment`, and xargs' `null` and `replace`; removing the no-value check in text and in argv; exact names only (no prefixes) in text and in argv; dropping the name-end check from the text lookahead (`--login-c` then read as `--login`).
    - The two argv mutations were re-run after a line split in `_program_at`, and both stayed red.
  - CPU (thread time, best of 3, load about 62-70), span mode at 1 MB, r20 -> r21:
    - word 0.41 -> 0.40, `token=x` 0.56 -> 0.57, `token=ab/cd+ef/g` 0.49 -> 0.52, `curl -u` 0.56 both ways;
    - a `sudo -u root curl` flood 0.55 both ways, a `sudo --login curl` flood 0.48 -> 0.53, a URL query 0.74 -> 0.76, userinfo 0.55 -> 0.58;
    - 20k argv wrapper words 0.19 -> 0.21 s.
    - The new wrapper inputs are linear from 64 KB to 256 KB: `sudo --login` 0.03 -> 0.11 s, a near-miss `--no-updatex` 0.03 -> 0.12 s, `env -u...C` 0.02 -> 0.07 s.
  - Affected files (round 18's 85 paths, the atomic-writes file and `Tests/UI/test_mcp_servers_mode.py`): 7981 passed, 57 failed, at load 62-85.
    - 48 of the failures are known base reds.
    - Nine are timing failures. Re-run alone 3 times, seven passed every time.
    - The control-plane `[hang]` audit-owner test failed 2 of 3, and it fails 2 of 3 on 72a3eb194a's redaction.py too (a process that has not exited; the file uses no redaction).
    - The corrupt-overrides wiring test failed 1 of 3; it flaked in round 20 too.
    - This run came before a line split in `_program_at` (same logic). The redaction suites, the two argv mutations, `Tests/MCP` and the ratchets ran after the split.
  - `Tests/MCP` alone: 2897 passed, 17 failed.
    - 11 are known base reds.
    - Six are timing failures. Five pass alone 3 of 3. The `[hang]` test fails alone 1 of 3 here and 2 of 3 on 72a3eb194a's redaction.py.
  - Ratchets 265 passed (serially). ruff F, ruff_gate, the markup check and preflight (scratch HOME) pass on the final code. `/verify` was not run; the coordinator runs it after a clean review.
- Left open: a long option missing from the tables (one a later sudo, env or xargs adds) is still read as taking the next word. Followed by a real program and then `curl`, it would hide that program's `-u` value.
Round 22 (2026-12-22, the round-21 review of 18b9a31ceb: no Major, no Minor, 2 Nits and a rule; one commit).
- Rule (the coordinator's decision, which the reviewer confirmed): a wrapper option the tables do not hold stops the parse, and the command is then not curl. This applies to long and short options, in text and in argv; the cost, a curl password shown behind an option the tables lack, is on the price list. The tables now hold every option of each wrapper:
  - short no-value letters: sudo `ABbEeHiKklNnPSsVv`, env `i0v`, xargs `0oprtx`, exec `cl`, command `pvV`. The value letters are round 21's.
  - long value names: sudo 13, env `argv0 chdir split-string unset`, xargs 6. The no-value names are round 21's 18, 9 and 12.
  - A unique prefix of one name reads as that name. A prefix of no name, or of several (`env --i`, `sudo --p`, `sudo --logi`), stops.
  - sudo's `-h` keeps its special case: a bare `-h` takes the next word as the host only when that word has no leading `-` and no `=`.
- N1: GNU xargs' `-e`, `-i` and `-l` take only a glued value. Each takes the rest of its cluster and never the next word, so `xargs -in sed curl -u s:x:reboot:e` runs sed and shows. `env -S`, `-Sx` and `--split-string[=x]` stop the parse, because their value is the command.
- N2: after `--` the next word is the program, even one that starts with `-` (`sudo -- -u x curl` runs `-u`). Only env and sudo take `NAME=x` words before the program (checked against sudo's man page and GNU and BSD env), and no option after one (`env FOO=1 -u x curl` runs `-u`). For xargs, exec, command and nohup, a `NAME=x` word is the program.
- One parser for both surfaces:
  - `_program_at` reads each wrapper through a `_Wrapper` table and `_option_width`. It returns None when the parse stops, and `redact_args` then reads no program, so neither curl's `-u` nor mysql's `-p` hides.
  - In text, `_CURL_STATEMENT_RE` takes a wrapper's words loosely, up to the first curl word (group `wrap`). `_runs_curl` keeps the match only when `_program_at` reads that word as the program.
  - The regex wrapper parse (`_short_value`, `_prefixes`, `_wrapper_pattern`, `_WRAPPER`, `_WRAPPER_OPTIONS`, `_WRAPPER_FLAGS`) is gone.
- Changed beyond the brief:
  - Two cases now show, and both are on the price list. `sudo time curl` shows: round 20's prefix let `time` follow a wrapper, but the wrapper's program is `time`. `sudo -u curl curl` shows in text: the text side reads only the first curl word, while argv still hides.
  - One case now hides in text as it does in argv: a wrapper named by path after another wrapper (`sudo /usr/bin/env curl`).
- Docs: the docstring's wrapper sentence and price list. The User Guide's wrapper paragraph is now a list, and its argv sentence has a showing example.
- Corpus: MUST_HIDE 240 -> 252, MUST_SHOW 373 -> 400, STRUCTURED 145 -> 176. There is one new adversarial input (`sudo -- ` x 9362).
  - Every case has rows in text and in argv: the unknown long and short stops, ambiguous prefixes, the four xargs clusters, the four `env -S` forms, `--`, `NAME=x` for each wrapper, and sudo's `-h` both ways.
  - MUST_HIDE keeps the common path: `sudo -u root`, `sudo --login`, `env -i FOO=1`, `xargs -n1`, `nohup`, `sudo FOO=bar`, `env --`, `xargs -i`/`-l5`/`-e`, `sudo -h host1`/`-hhost1` and `--pro=x`.
- Verified on fix/console-ux-E-chrome, 2026-12-22.
  - Tests first: on 18b9a31ceb's redaction.py, 41 of 1156 are red (21 MUST_SHOW, 19 STRUCTURED, and one MUST_HIDE, `sudo -h -u root curl`, where round 21 took `-u` as the host). The rows that pass there are common-path pins that already hid.
  - Mutations: 19 of 19 red. They covered:
    - the rule: an unknown long option back to taking no word, or the next word; an unknown short letter as a flag, or as a value letter; an ambiguous prefix read as its first match;
    - N1: `e`, `i` and `l` each as a no-value letter; the `env -S` stop removed, and short only or long only;
    - N2: the `--` stop removed; `NAME=x` skipped for every wrapper;
    - sudo's `-h`: the `-` check dropped, the `=` check dropped, the host always taken (round 21's reading), the host never taken;
    - the text side: no `_runs_curl` check, and a check that accepts any program.
    - One draft mutation applied the host rule to every value letter. No row could catch that, so it was replaced by the two "always" and "never" host mutations, and their rows (`sudo -h -u root curl` hides, `sudo -h A=1 -u x curl` shows) came in with them.
  - CPU (thread time, best of 3, load about 57), span mode at 1 MB, r21 -> r22:
    - word 0.40 both ways, `token=x` 0.69 both ways, `curl -u` 0.57 both ways, `xargs -in` 0.46 -> 0.45, a URL query 0.77 -> 0.74;
    - wrapper floods cost more, because each wrapper statement now runs the parser in Python: `sudo -u root curl` 0.54 -> 0.61, `sudo --login curl` 0.55 -> 0.68, `env -i FOO=1 curl` 0.47 -> 0.64;
    - one 500 KB `sudo -u x ...` lead 0.21 -> 0.27 s, and 20k argv wrapper words 0.21 -> 0.20 s;
    - the new adversarial `sudo -- ` input passes the linearity test.
    - This was measured before two table lines were split (the same logic).
  - Affected files (round 18's 85 paths, the atomic-writes file and `Tests/UI/test_mcp_servers_mode.py`): 8057 passed, 52 failed, at load 57-74.
    - 48 of the failures are known base reds.
    - Four are timing failures, and all four pass alone 3 of 3: the control-plane local-hub timeout, the two external-catalog custody tests, and a settings permission-summary held-write journey that uses no part of the wrapper parse.
  - `Tests/MCP` alone: 2974 passed, 11 failed, all 11 known base reds.
  - Ratchets 265 passed (serially). ruff F, ruff_gate, the markup check and preflight (scratch HOME) pass on the final code. `/verify` was not run; the coordinator runs it after a clean review.
- Left open: `sudo -u curl curl -u` in text (only the first curl word is tried) and `sudo time curl` both show (see above), and an option a later sudo, env or xargs adds now stops the parse and shows.
Round 23 (2026-12-22, the round-22 review of 9039b4cdb4: 3 Majors, 2 Nits and 2 doc leftovers; one commit). All three Majors sit in the text-side curl scoping, and each already hid at 18b9a31ceb. Every repro ran a marker in a throwaway container.
- M1: an unquoted expansion in a wrapper word was read as one word, but the shell can drop or split it. With `E` empty, `env -u $E curl sed -u s:x:m1:e` runs `env -u curl sed ...`. The same holds for `exec -a $E`, `xargs -I $E`, `env -u {,}`, `sudo -p ${E}`, `-p$E` and `-p *`.
  - `_runs_curl` now keeps a match only when every wrapper word fullmatches `_PLAIN_WORD_RE`: `[A-Za-z0-9_@%+=:,./-]`, or `{}` alone (`xargs -I {}`).
  - `~` and `#` are not plain either.
  - Argv has no shell, so `$E` is just a word there (pinned).
- M2: a line that a `\` line end joins to the one before started a statement (`env -u \`, then `curl sed ...` on the next line).
  - `_starts_statement`'s parity check is now `_continued`.
  - `_runs_curl` refuses a match that starts a continued line, unless a `;`, `&`, `|`, `(` or backtick starts it (`echo a \`, then `; curl` on the next line, still hides).
- M3: a `#` comment did not end the statement, so its `\` continued it, and its quote (`# it's`, `# say "hi`) opened a string across lines.
  - In the body, a blank or a `\` line end followed by `#` now ends the statement.
  - The comment is left out of the span. Taking it in would change nothing, since the span only scopes curl's `-u`.
  - In the wrapper words, `#` is not plain (`sudo -p #x curl`).
- Defence in depth (the coordinator's decision): curl's `-u` password hides only when it has no `:`, in text (`_CURL_USER_RE`) and in argv.
  - Every M1-M3 repro, and every round 19-22 program-confusion hole, hid a GNU sed `s:...:...:e` script, whose "password" always holds a `:`.
  - What a misread can still hide is a word like the `x/e` of `s/x/m1:x/e`. That is ceiling (i).
  - The cost, a curl password with a `:` shows, is on the price list.
- mysql `-p`: there is no text-side rule (`-pX` hides only in argv, in `redact_args`), so text errs toward showing.
  - In argv the program comes from `_program_at` over literal words, so no expansion, line end or comment can mislead it. Only a wrong option table could, and since round 22 an unknown option stops the parse. No change.
- Nit: after `--` the next word is the program, `NAME=x` too, so `sudo -- FOO=bar curl -u` shows.
  - This holds for every wrapper, so `env -- FOO=1 curl` shows too, though GNU env reads `FOO=1` there. That errs toward showing and is on the price list.
- Nit: a long option that takes no value, given `=`, stops the parse (`sudo --login=`, `env --null=`, `xargs --verbose=x`).
  - The names that take an optional `=x` moved to `long_optional`, and they still take it: sudo's `preserve-env`; env's `block-signal`, `default-signal` and `ignore-signal`; xargs' `eof`, `max-lines` and `replace`.
- Nit: `_ASSIGN_ARG_RE`'s comment now names env and sudo.
- Docs:
  - the docstring's Rule B (a round-23 sentence) and its price list;
  - the User Guide's curl paragraph (the no-`:` rule, `\` line ends, comments, continued lines);
  - the User Guide's wrapper list (`--` before `NAME=x`, `--login=`, expansions in text).
- Corpus: MUST_HIDE 252 -> 279, MUST_SHOW 400 -> 502, STRUCTURED 176 -> 186, plus four adversarial inputs (blanks before `#`, a `\` line end before `#`, continued lines, wrapper words that are not plain).
  - Each repro is a MUST_SHOW row on plain text, a script, a Makefile recipe and a CI `run: |` block.
  - So is the same shape with a password the no-colon rule still hides (`-u admin:S1`, or a `docker run -u admin:S1` line after the comment), so each row shows only by its own fix.
  - MUST_HIDE rows on the same four surfaces: `curl ... # comment`, `sudo -u root curl`, `env -i FOO=1 curl`, `curl \` then `-u admin:S1`, a comment line before curl, `curl ... # ok` then a sed line, and `xargs -I {} curl`. Also optional-`=x` forms, and `echo a \` then `; curl`.
- Verified on fix/console-ux-E-chrome, 2026-12-22.
  - Tests first: on 9039b4cdb4's redaction.py, 109 of 1299 are red (102 MUST_SHOW, 7 STRUCTURED).
    - Every new MUST_HIDE row, the argv `$E` pins and the optional-`=x` rows pass there, as pins should.
    - One draft row, `sudo # curl -u admin:S1 h`, already showed on the base (a lone `#` reads as the program), so it became `sudo -p #x curl`.
    - No existing row changed its expectation: none hid a curl password with a `:`.
  - Mutations: 17 of 17 red (`r23_mut.py` in the session scratchpad). They covered:
    - M1: the plain check removed, and each of `$`, `{}`, `*`, `?`, `[]` and `~` allowed back;
    - M2: the continuation check removed, and applied to `;`-started statements too;
    - M3: the blank-then-`#` stop removed, the line-end-then-`#` stop removed, and `#` allowed in wrapper words;
    - the no-colon rule removed, in text and in argv;
    - each Nit reverted: `NAME=x` after `--`, `=x` on a no-value long option, and the optional names left unread.
    - One draft piece was dropped instead: a regex tail that took the comment into the span. Taking it in or leaving it out cannot change what hides, so no mutation could fail on it.
  - CPU (thread time, best of 3, load about 84; the noise is about 0.1 s, and `token=x`, whose path did not change, moved 0.11), span mode at 1 MB, r22 -> r23:
    - word 0.39 both ways, `sudo -u root curl` 0.59 -> 0.58, a URL query 0.73 -> 0.72;
    - curl-dense text costs up to 0.1 s more, for the `sep` group and `_continued` on each match: `curl -u` 0.49 -> 0.60, `env -i FOO=1 curl` 0.52 -> 0.58, `curl ... # it's` 0.51 -> 0.57, `curl \` lines 0.58 -> 0.64;
    - 20k argv wrapper words 0.19 -> 0.18 s;
    - the four new adversarial inputs pass the linearity test.
  - Affected files (round 18's 85 paths, the atomic-writes file and `Tests/UI/test_mcp_servers_mode.py`): 8179 passed, 73 failed, 2 errors, at load 85-95 (1 h 24 min).
    - 49 of the failures are known base reds.
    - 24 are load failures: run alone 3 times, 19 passed every time.
    - Seven of the eight repeaters fail on 9039b4cdb4's redaction.py too: the client-catalog kill-retry, the `[hang]` audit owner, two local-hub deadline tests, corrupt-overrides, and the worktree child-write pair.
    - The eighth, the approval focus-enter journey, failed 2 of 6 alone and 1 of 3 on the base, with the same focus-set assertion. Its cards hold no curl, comment or wrapper text.
  - `Tests/MCP` alone: 3112 passed, 16 failed.
    - 11 are known base reds.
    - The other 5 are the timing tests above: three fail on the base, and both custody tests passed alone 3 of 3.
  - Ratchets 265 passed (serially). ruff F, ruff_gate, the markup check and preflight (scratch HOME) pass on the final code. `/verify` was not run; the coordinator runs it after a clean review.
- Left open, all erring toward showing:
  - a curl statement a `\` line end joins to the line before (`sudo -u root \`, then `curl` on the next line);
  - `env -- FOO=1 curl`;
  - `sudo FOO=1 -u root curl` (sudo reads options after `NAME=x`; the parse does not);
  - `foo\` then `#x` on the next line, read as a comment though the shell joins it into `foo#x`.
Round 24 (2026-12-22, the round-23 review of eb310e7495: 2 Majors, 1 Minor and 1 Nit, all in the text-side curl scoping; one commit). The text-side curl `-u` rule is removed, not patched again: approval integrity outranks hiding a secret (the coordinator's decision).
- Why: each round from 19 to 23 found a shell reading in which the text parse took `curl` for the command while the shell ran GNU sed, whose `-u s:...:e` script then hid on the approval card.
  - Round 19: `sed -u s:.*:/x:e` itself, before any scoping.
  - Round 20: `$(` and backticks inside the statement, `$'...'`, and a wrapper option's value (`sudo -u curl sed`).
  - Round 21: env's `-a`, `-L` and `-U` values, value clusters (`env -uC sed curl`), and long options that take no value.
  - Round 22: unknown wrapper options, ambiguous prefixes, `env -S`, and xargs' glued-only `-i`, `-e` and `-l`.
  - Round 23: expansions in wrapper words (`env -u $E curl`), `\` line ends and `#` comments.
  - Round 23's review: an expansion in curl's directory (`S='sed -i'`, then `$S/curl -u s,x,m8,ew:y f`), a separator inside quotes (`x=';curl\' sed -u ...`), and a `;` inside the data xargs reads (`echo '-i;curl -u ...' | xargs sed`, in each quoting and a here-doc). The no-colon rule did not stop them: text hid the whole `user:pass` word, so `s,x,m8,ew:y` hid.
- Removed from redaction.py:
  - `_CURL_USER_RE` and its `_SPAN_PATTERNS` entry (the crossing scan's `_SPAN_PATTERNS[2:]` is now `[1:]`, the same patterns);
  - `_CURL_STATEMENT_RE` with its `sep` group, `_CURL_NAME`, `_WORD` and `_PLAIN_WORD_RE`;
  - `_runs_curl`, `_within`, and the curl scan in `_redact_spans`.
  - Kept: `_continued` and `_starts_statement` (the `_COMMAND_SECRETS` position rule), and `_program_at` with the `_Wrapper` tables (argv).
  - 1428 -> 1371 lines.
- Text, and argv elements read as text (`["sh", "-c", "curl -u a:b h"]`, a `command` string): curl's `-u` or `--user` never hides.
- Argv where the program is a literal word: unchanged. Only the part after the first `:` hides, and only when it holds no `:` and passes `_INERT_RE`, so the user name always shows (`["curl", "-u", "alice:S1", "h"]` gives `alice:***`, behind `sudo -u root` too).
  - `["curl", "-u", "s,x,m8,ew:y", "f"]` shows `s,x,m8,ew:***`, which I think is acceptable. In argv no shell re-reads the words, so curl is the program and `y` is its password. That is ceiling (i), now named in the docstring. (Corrected in round 25: a `program` or `command` key could misread the program too, and the part before the `:` is not always the one that names sed's command: `s,^.*:,m,e` hides `,m,e`.)
- mysql `-p`: argv-only, unchanged.
- The Nit (`curl -u a:b >#\`, then a sed line) went with the rule; it stays as MUST_SHOW rows.
- The new price: curl's `-u` password in any file's text shows (`curl -u admin:S1 https://h`). It is on the docstring's price list and in the User Guide.
- Docs:
  - the docstring's Rule B (the text sentence now gives the removal and its reason; the wrapper parse moved to the argv sentence), ceiling (i) and the price list;
  - `_WRAPPERS`'s comment (argv only);
  - the User Guide's curl paragraph (it shows in text, and why), and the wrapper list, moved under the argument-list item with argv examples.
- Corpus: MUST_HIDE 279 -> 202, MUST_SHOW 502 -> 605, STRUCTURED 186 -> 195.
  - All 77 text-side curl MUST_HIDE rows became MUST_SHOW rows for their `user:pass`, with round 23's rows on all four shell surfaces.
  - F, G, H (single quotes, double quotes, a backtick, a here-doc) and the Nit are MUST_SHOW rows on the four surfaces.
  - STRUCTURED: `alice:***` alone and behind `sudo -u root`; `s,x,m8,ew:***`. These show: `alice:pa:ss`, `alice:pa$$w0rd`, `alice:x/../marker`, `alice:{a,b}`, `sh -c "curl -u a:SECRET1 h"`, and a `command` string.
  - test_redaction.py: the 18 adversarial inputs that only fed `_CURL_STATEMENT_RE`, and its name in the linearity tuple, are deleted.
- Verified on fix/console-ux-E-chrome, 2026-12-22.
  - Tests first: on eb310e7495's redaction.py, 105 of 1316 are red (103 MUST_SHOW, plus the `sh -c` and `command` STRUCTURED rows). The argv pins pass there, as pins should.
  - Mutations: 5 of 5 red (`r24_mut.py` in the session scratchpad).
    - Text curl hiding put back: the whole `user:pass` (180 red), or only the password (180).
    - Argv hides the user name (34).
    - Argv's no-colon check dropped (5).
    - Argv's `_INERT_RE` check dropped (first 1 row, the `$(reboot)` one; with three more pins, 4).
  - Redaction suites at the final code: 1316 passed.
  - Affected files (round 18's 85 paths, the atomic-writes file and `Tests/UI/test_mcp_servers_mode.py`): 8210 passed, 59 failed (1 h 1 min).
    - 48 of the failures are known base reds.
    - 11 are load failures. Their 9 test functions (46 cases) ran alone 3 times, and 7 passed every time.
    - The two repeaters fail on eb310e7495's redaction.py too: the local-hub lifecycle deadline (a known flake), and the buddy pending-decision layout test (2 of 3 runs on the base, a Button display assertion; its cards hold no redacted text).
  - `Tests/MCP` alone: 3130 passed, 15 failed.
    - 11 are known base reds, the bridge outer-timeout hang among them.
    - The other 4: the lifecycle deadline above, and the two custody tests and the typed-result cancellation, which passed alone 3 of 3.
  - Ratchets 265 passed (serially). ruff F, ruff_gate, the markup check and preflight (scratch HOME) pass on the final code. `/verify` was not run; the coordinator runs it after a clean review.
- Left open: none in text, since curl's `-u` no longer hides there. In argv, a misread program could still hide a colon-free inert tail (ceiling (i); round 25 narrows the key case).
Round 25 (2026-12-22, the round-24 review of c3e2719e23: no Major, 1 Minor and 3 Nits; one commit).
- m1: a `program` or `command` key overrode the list's own first word in Details. `{"command": "curl", "argv": ["sed", "-u", "s,^.*:,m,e", "f"]}` hid `,m,e`, which is sed's command and its `e` flag; `{"program": "curl", "command": "sed", "args": [...]}` did too.
  - `redact_for_review` now takes the program from the keys only when (a) `program` and `command`, if both are given, name the same program as program words are read (`_file_name`, lowercased, `.exe` dropped, so `/usr/bin/curl` and `CURL.exe` agree), and (b) the list starts with an option, which cannot name its own program.
  - Any other list is read alone. So under `command: curl`, `["curl", "-u", "a:S1"]` still hides, and `["https://h", "-u", "a:S1"]` shows. That is the price: the list might be the whole command.
  - The hub (`mcp_servers_mode.py`, `mcp_workbench.py`) still passes `program=command` straight to `redact_args`. A local server's launch config runs `command` with `args`, so its args never name their own program, and `["https://h", "-u", "admin:…"]` hides there. `test_the_hub_reads_a_local_server_command_as_its_program` now pins that form on both hub surfaces. Rule (b) is not applied there, because it would only show passwords that the hub knows are curl's.
  - virtual_cli's card target still reads `command` plus `argv`, since that provider runs `command` with `argv`. The corpus harness skips its virtual_cli comparison for a list that Details reads alone.
  - The docstring and the User Guide now say exactly this. The sentence "a `program` argument is believed over the list's first argument" is gone.
- n1: curl's `-u` is gone from the docstring's `_literal_span` list and from the `info` comment.
- n2: ceiling (i) now says what a misread hides: the colon-free inert part after the first `:`. That part is a sed script's command and `e` flag when the `:` sits in its regex (`s,^.*:,m,e` hides `,m,e`). A misread needs a wrong wrapper table, or a believed key over a list that starts with an option. Round 24's notes are corrected in place.
- n3: the header pattern is out of the crossing scan again (`_SPAN_PATTERNS[2:]`), on this reasoning rather than a test.
  - `_window_cut` cuts only just after a `\n` (`_LINE_START_RE`), and `_crossing_end` counts a match only when `match.start() < cut <= end`. So a crossing match would have to hold the `\n` at `cut - 1`.
  - The header pattern is built from `[ \t]`, literal letters, `:`, `[A-Za-z0-9._~+/-]` and `=`. Under `re.I` its letters also match `İ`, `ı`, `ſ` and `K` (the full list, by a scan of every code point), never a line break, so no match holds one. The URL userinfo pattern, never in the scan, excludes `\s` in the same way.
  - `_crossing_end` has no other caller; a `limit` cut does not use it.
  - So no input can tell `[1:]` from `[2:]`, and no slice mutation can go red. The slice's comment gives the reason.
- Corpus: STRUCTURED 195 -> 202.
  - These show: the two repros and the `https://h` price row.
  - These hide `a:***`: under `command`; under an agreeing `program` and `command`; under `/usr/bin/curl` with `CURL.exe`; and with the list naming curl itself.
  - The round-20 nit comment is reworded, since a key no longer beats a list that names sed.
- Verified on fix/console-ux-E-chrome, 2026-12-22. Line 1 of every log gives c3e2719e23 plus the git blob ids of the changed files.
  - Tests first: on c3e2719e23's redaction.py, 3 of 1323 are red (the two repros and the price row). The hide rows and the hub pin pass there, as pins should.
  - Mutations: 5 of 5 red (`r25_mut.py` in the session scratchpad), each first checked in memory to change what it targets:
    - the key always wins over the list (3);
    - rule (a) dropped (1);
    - rule (b)'s option check dropped (2);
    - rule (a) on raw words (1);
    - rule (b) applied to the hub too (1).
  - Redaction plus every approval suite (`Tests/Chat/test_approval_*`, `Tests/UI/test_approval_*`): 1528 passed. `Tests/UI/test_mcp_servers_mode.py`: 67 passed.
  - `Tests/MCP` alone: 3141 passed, 11 failed. 10 are known base reds. The 11th, the typed-result cancellation (`before_write`), passed alone 3 of 3.
  - Ratchets 265 passed (serially). ruff F, ruff_gate, the markup check and preflight (scratch HOME) pass on the final code. `/verify` was not run; the coordinator runs it after a clean review.
- redaction.py: 1371 -> 1387 lines; the docstring and comments account for most of it.
Round 26 (2026-12-22, the round-25 review of 3c5d4855d0: no Major, 1 Minor and 2 Nits; one commit). The review confirmed both round-25 departures from the code: hub args come only from LocalMCPStore profiles and run through `create_subprocess_exec`, and virtual_cli runs `registry.execute(command, argv)` over a command enum.
- m1 (present since round 24): a command line in a `program` or `command` key was read as the program its last `/` segment names, since `_file_name` keeps only the text after the last `/` or `\`. So `{"command": "sed -i/curl", "args": ["-u", "s,^.*:,m17,e", "/tmp/f"]}` hid `,m17,e`, and so did `sed${IFS}-i/curl`, `sed --in-place=/curl` and the `program` form; the reviewer ran m17 to m19 in a container. A key that is no string was skipped rather than counted as a disagreement, so `{"program": ["sed"], "command": "curl", ...}` hid too.
  - `redact_for_review` now believes the keys only when every `program` or `command` key present (by `in`, so `None`, a list, a number or a mapping counts) is a string that fullmatches the new `_PROGRAM_WORD_RE`, `[A-Za-z0-9._+/\\:-]++`. No existing regex fits: `_INERT_RE` refuses a leading `/` (`/usr/bin/curl`), and `_REFERENCE_RE` holds no `/`. Otherwise no program comes from the keys and the list is read alone.
  - The price: `C:\Program Files\curl\curl.exe` holds a space, so curl's password shows under it. It is in the docstring and the User Guide.
  - The hub path is unchanged (it exec-launches `command`, so a command line there is a relative file, ceiling (i)); its pin passes.
  - The User Guide's program sentence and the docstring state the rule. That also removes the round-25 contradiction, where "if the tool gives both, `program` and `command` name the same one" was false for a key that is no string.
- n1: the n3 note now lists every character that `[A-Za-z]` matches under `re.I` outside ASCII: `İ`, `ı`, `ſ` and `K`. A scan of every code point found exactly those four; the conclusion is unchanged.
- Battery hygiene: the unused `P = approval_presentation.py` is gone from `r25_mut.py`, and `r26_mut.py` has none. Departure (ii) cannot be pinned by any valid call: the reviewer's brute force (`r25_vcli.py`) found no valid virtual_cli call where Details and the target differ. The command enum (`ls`, `cat`, `grep`, `find`, `stat` and the `git_*` commands) holds no curl, mysql or wrapper, and `parse_request` accepted no list that, read alone, names one.
- Corpus: STRUCTURED 202 -> 211.
  - These show: the four command-line repros, a `program` that is a list, a number or a mapping beside `command: curl`, and the `C:\Program Files\…` price.
  - This hides `a:***`: `command: /usr/bin/curl`.
- Verified on fix/console-ux-E-chrome, 2026-12-22 to 2026-12-23. Line 1 of every log gives 3c5d4855d0 plus the git blob ids of the changed files.
  - Tests first: on 3c5d4855d0's redaction.py, the 8 new show rows are red (the `/usr/bin/curl` pin passes there). A 9th red in that run, the approval row's "Until Chatbook exits" label paint, fails under load on both codes and passed alone 3 of 3. It holds no redacted text.
  - Mutations: 4 of 4 red (`r26_mut.py`), each first checked in memory to change what it targets:
    - the plain-word check dropped (5);
    - a non-string key skipped (3);
    - the word admits a space (3);
    - the word admits `${}` (1).
  - Redaction plus every approval suite: 1536 passed and 1 failed, the label flake above. `Tests/UI/test_mcp_servers_mode.py`: 67 passed.
  - `Tests/MCP` alone: 3147 passed, 14 failed. 11 are known base reds. The other 3 are the two custody tests and the typed-result cancellation (`after_write`), which passed alone 3 of 3.
  - Ratchets 265 passed (serially). ruff F, ruff_gate, the markup check and preflight (scratch HOME) pass on the final code. `/verify` was not run; the coordinator runs it after a clean review.
- redaction.py: 1387 -> 1396 lines.
Round 27 (2026-12-23, the round-26 review of 3f2ba34d00: 1 Minor and 1 Nit; one commit).
- m1 (present since round 23): in argv a shell separator did not end curl's reading. `redact_args` decided curl once and applied it to every later element. A tool that joins `command` plus `args` for `sh -c` (Node's `spawn(..., {shell: true})`) starts a new statement at `;`, `|` or `&&`, so sed's `e` tail hid. Repros: `{"command": "curl", "args": ["-k", ";", "sed", "-u", "s,^.*:,m21,e", "/tmp/fa"]}`, `["curl", "-u", "a:b", ";", "sed", …]`, `["curl", "h", "|", "sed", …]`, `["curl", "h;", "sed", …]` and `&&`. The reviewer ran m21 to m23; the exec'd control did not run.
  - `redact_args` now keeps a running `joined` flag: from the first element holding a `_SHELL_STARTS` character (`;`, `&`, `|`, `(`, `\n`, backtick), the curl and mysql rules are off for that element and the rest of the list. That includes a wrapper's words before the program (`["sudo", "-u", "x;sed", "curl", …]`). Stopping at that element or after it reads the same, since `_INERT_RE` refuses each of those characters in a password.
  - Why that set is closed (the argument is in the docstring next to ceiling (i)). In the POSIX grammar with bash's additions, a command starts only after a control operator (`;`, `&`, `|`, newline, and `;;`, `&&`, `||`, `|&`, `;&`, `;;&`), or inside a subshell or a command, process or arithmetic substitution, each opened by `(` (`$(`, `<(`, `>(`, `$((`) or a backtick.
    - `)` is not needed: `case … in x)` needs `case` where a command starts, which follows one of the above.
    - Reserved words (`then`, `do`, `{`, `!`, `time`, `coproc`), aliases and assignments act only where a command starts. A here-doc body needs a newline.
    - An expansion without `(` or a backtick runs no command the list names. `${x@P}` and arithmetic subscripts run only what a variable already holds, and the list sets none without a command start.
    - History expansion is off under `-c`.
    - `#` only removes words.
  - Line ends, checked here with harmless `echo` commands: bash 3.2, dash and macOS `/bin/sh` split only at `\n`. `\r`, `\v`, `\f`, NEL, U+2028 and U+2029 stay in the word (`printf 'echo A<c>echo B'` gave one line for each). No bash 5 is installed here. The round-27 review ran the same check in a GNU bash 5.2.37 and dash 0.5.12 container (`r27/control_out.txt` and `r27/driver_out.txt` in the session scratchpad): `true<CR>m52` gave `$'true\rm52': command not found` under bash 5.2.37, and separators #1 to #6 stayed in the word in both shells.
    - A `\` at an element's end quotes only the joining space (`x\ ` then a newline element still splits, at that element's own `\n`). A `\` plus newline continuation joins lines, so it removes a separator and never adds one.
    - So `\r` is not in the set, pinned by a hide row: `["curl", "h\r", "-u", "a:S1"]` still hides.
  - The price: `["curl", "https://h/?a=1&b=2", "-u", "u:S1"]` shows `S1`, because the `&` comes before `-u`. With `-u` first it still hides. The price is in the docstring and the User Guide.
  - The hub path shares `redact_args`, so an arg holding one of these characters now shows curl's `-u` there too. That errs toward showing, and the hub's pins still pass.
- n1: `{"program": None, "command": "curl", "args": ["-u", "a:S1"]}` is a show row, and the `value.get(name) is not None` mutant is in the battery.
- Corpus: STRUCTURED 211 -> 228.
  - These show: m21, the five lead forms (`|`, `h;`, `&&`, a newline element, `||`), a backtick and a `$(` substitution around sed, `<(sed`, a separator in sudo's words, mysql after `;`, the `&`-URL price, and the `None` key.
  - These hide: m22 and `<(sed` keep `a:***` for curl's own `-u` before the separator; `-u` before an `&` URL; mysql `-p***` before `-e "select 1; select 2"`; and the `\r` element.
  - My draft rows `["curl", "$(x)", "sed", …]` and a backtick-`x` form were wrong, since the words after them stay curl's. They became substitutions that wrap sed.
- Verified on fix/console-ux-E-chrome, 2026-12-23. Line 1 of every log gives 3f2ba34d00 plus the git blob ids of the changed files.
  - Tests first: on 3f2ba34d00's redaction.py, 13 of 1554 are red, all of them new show rows. The hide pins, the `\r` pin and the `None` row pass there (the `None` row since round 26).
  - Mutations: 10 of 10 red (`r27_mut.py`), each first checked in memory:
    - no stop (13);
    - `(` dropped from the set (2);
    - the stop applied to the whole list (4);
    - `None` not counted as given (1);
    - each of `;` (5), `&` (2), `|` (2), `\n` (1) and the backtick (1) dropped;
    - `\r` added (1).
  - Redaction plus every approval suite: 1554 passed. `Tests/UI/test_mcp_servers_mode.py`: 67 passed.
  - `Tests/MCP` alone: 3164 passed, 14 failed. 11 are the known reds. The other 3 pass when run alone, three times each:
    - `test_external_catalog_worker_ownership` custody[False] and custody[True], the known timing flakes.
    - `test_redaction.py::test_a_short_line_after_a_hidden_run_is_hidden`. This one is not round 27's doing. Its fixture makes a new random key on every run, and the test sets the last line to `[:12] + "=="`. When the key's last line is exactly 12 characters ending in one `=`, that gives `X===`, which shows. Over 400 random keys this happened once each for 3f2ba34d00's redaction.py and the new one, on the same key. A key whose last line is 10 characters plus `==` breaks it the same way (`====`).
    - Fixed in the test, not the product. The last line is now always 12 characters plus `==` (`lines[-2].rstrip("=")[:12].ljust(12, "A") + "=="`), so it is short, it has at most two `=`, and the block still does not decode, which is the failed-check path round 6 is about. A one-off check: the test as it was at fa7b1aef4c fails on a pinned key of each shape and the edited test passes on both; the new line passes on 2000 random keys, none of whose blocks decode. `rstrip("=")[:12] + "=="` alone rebuilds the original line on the `==` shape, so that block decodes. `test_redaction.py`: 120 passed; `ruff --select F` and `ruff_gate.py` pass.
  - Ratchets, run serially: 265 passed. `ruff --select F`, `ruff_gate.py` and the markup check pass. `preflight.sh`, run with a scratch HOME, passes.
- redaction.py: 1396 -> 1416 lines; 4 are code (one a comment), the rest the docstring's argument.

Round 28 (2026-12-23, the round-27 review of 1be701fabf: 1 Minor; one commit).

- m1 (present since round 23): when a tool joins argv for `sh -c`, the words `_program_at` reads could name a different program without any of round 27's six characters. The forms:
  - `["sed -i/curl", "-u", "s,^.*:,m42,e", "/tmp/f1"]`, and the same with `${IFS}`, a tab, or `'sed'`, or under `env` or `sudo`;
  - the redirections `>/tmp/curl`, `2>/tmp/curl`, `</tmp/curl` and `env >/tmp/curl` before `sed`;
  - the assignment `X=/curl` before `sed`;
  - `["env", "-u", ">", "curl", "v", "sed", …]`, where `_program_at` took `>` as `-u`'s value but the shell reads `> curl` as a redirection.

  The reviewer ran each one in bash 5 and dash, and the exec'd controls did not run.
  - The docstring now states the invariant next to the six-character argument. A hidden value harms only if the program runs it, so the program is what must agree. It agrees under exec and `sh -c` exactly when every word `_program_at` reads is one the shell reads as that same single literal word. Once it agrees, round 27's stop covers any later command.
  - `_program_at` now returns None unless two checks pass:
    - every wrapper name and the program word match `_PROGRAM_WORD_RE` (`[A-Za-z0-9._+/:-]`);
    - every word before the program matches `_LITERAL_ARG_RE`, which is the same class plus `=`.
  - The classes come from POSIX quoting. They leave out every character that is special in a word: whitespace, `| & ; < > ( ) $`, the backtick, `\ " '`, `* ? [`, `{ }`, `~` and `#`. `=` is allowed only after the first word, because a shell reads an assignment only before the command name. No existing row needed `,`, `@` or `%`, so neither class had them. That was too narrow: round 29 added them, with an empty `{}`, to `_LITERAL_ARG_RE` after the review found `xargs -I {}` and `--preserve-env=PATH,HOME` showing.
  - `\` is out of both classes, for keys too, since `_PROGRAM_WORD_RE` is also the key check. A shell reads `\` as an escape, so the invariant has no exceptions.
    - The price, stated in the docstring and the User Guide: `C:\Windows\System32\curl.exe` as argv[0], and `C:\bin\curl.exe` as a key, show curl's password. This sits beside the existing `C:\Program Files` price.
    - The argv[0] row changed from a hide row to a show row. No `C:\bin\curl.exe` or `y\curl` hide row existed, so the key row is new.
  - Two round-23 hide rows became show rows: `["env", "-u", "$E", "curl", "-u", "a:…"]` and `["sudo", "-p", "*", "curl", "--user=a:…"]`. They hid while argv was read as having no shell, but a shell expands `$E` and `*`.
  - The check lives in `_program_at`, which every caller reaches through `redact_args`, so the hub's `command` goes through it too. A hub command with a space or `\` now shows curl's and mysql's passwords. Round 27's stop already applied on the hub in the same way.
  - Rows:
    - the 12 lead forms above;
    - `["X=/env", "curl", …]`, whose first word a shell reads as an assignment (it pins the wrapper-name check);
    - the key row;
    - the 3 converted rows.

    The named hide rows stay green: `curl -u a:…`, `sudo -u root`, `--preserve-env=PATH`, `env -i FOO=1 curl`, `/usr/bin/curl` and `CURL.exe`.
- Verified on fix/console-ux-E-chrome, 2026-12-23. Line 1 of every log gives 1be701fabf plus the git blob ids of the changed files.
  - Tests first: on 1be701fabf's redaction.py, 17 of 1568 are red, and all 17 are the new and converted rows.
  - Mutations: 7 of 7 red (`r28_mut.py`), each checked in memory first, and redaction.py was unchanged afterwards (cmp). Red count per mutant:
    - no literal check: 16;
    - the check on the program word only: 4, the lone-`>` row among them;
    - `\` allowed back: 2;
    - `=` allowed in the program word: 2, `X=/curl` among them;
    - whitespace allowed: 6;
    - `=` dropped between words: 5, the `NAME=x` and `--preserve-env=PATH` hide rows;
    - no wrapper-name check: 1, `X=/env`.
  - Redaction plus every approval suite: 1568 passed. `Tests/UI/test_mcp_servers_mode.py`: 67 passed.
  - `Tests/MCP` alone: 3179 passed, 13 failed. 11 are the known reds. The other 2 are the `test_external_catalog_worker_ownership` custody[False] and custody[True] timing flakes, which passed when run alone three times.
  - Ratchets, run serially: 265 passed. `ruff --select F`, `ruff_gate.py` and the markup check pass. `preflight.sh`, run with a scratch HOME, passes.
- redaction.py: 1416 -> 1441 lines. 5 code lines are changed or added (2 of them new), 3 are comment lines, and the rest are docstring.

Round 29 (2026-12-23, the round-28 review of 96e9e8edbc: 1 Minor, display only; one commit).

- m1: round 28's in-between class, `_LITERAL_ARG_RE`, was narrower than POSIX needs. `,`, `@`, `%` and an empty `{}` all reach the program unchanged in bash 5 and dash (the reviewer's `r28/literal_out.txt` and `r28/braces_out.txt`), yet these shapes showed curl's password:
  - `xargs -I {}`, `xargs -I{}` and `xargs -i{}`;
  - `xargs -I %` and `xargs -d ,`;
  - `sudo --preserve-env=PATH,HOME` and `sudo -u u@d`;
  - `env A=a,b` and `env A=@x`.

  `xargs -I {}` had hidden at round 27, so this was a round-28 regression.
  - `_LITERAL_ARG_RE` is now `(?:[A-Za-z0-9._+/:=,@%-]|\{\})++`, and `_PROGRAM_WORD_RE` is unchanged. The docstring gives the reason for each addition:
    - `,` matters only inside a brace expansion, which needs a `{` with content before its `}`;
    - `@` expands only as `$@` or `@(`, which need `$` or `(`;
    - `%` is a job spec only as a command word, and these words never are one;
    - an empty `{}` is never expanded.
  - A `{` must be followed at once by `}`, so `{,}`, `{a}` and `{a,b}` still fail. Bash expands `{,}`, though the reviewer's run shows it leaves `{a}` literal.
  - Rows:
    - nine hide rows, which are the shapes above;
    - three show rows: `xargs -I` with `{,}`, `{a,b}` and `{a}`.
- Verified on fix/console-ux-E-chrome, 2026-12-23. Line 1 of every log gives 96e9e8edbc plus the git blob ids of the changed files.
  - Tests first: on 96e9e8edbc's redaction.py, 9 of 1580 are red, all of them the new hide rows. The three show rows pass there, as pins should.
  - Mutations: 5 of 5 red (`r29_mut.py`), each checked in memory first, and redaction.py was unchanged afterwards (cmp). This covers the over-narrowing that round 28's battery missed. Red count per mutant:
    - `,` dropped: 3;
    - the `\{\}` alternative dropped: 3;
    - any `{…}` allowed (`\{[^}]*\}`): 3, the brace show rows;
    - `@` dropped: 2;
    - `%` dropped: 1.
  - Redaction plus every approval suite: 1580 passed.
  - `Tests/UI/test_mcp_servers_mode.py` plus `Tests/UI/test_mcp_workbench.py`: 432 passed.
  - `Tests/MCP` alone: 3194 passed, 10 failed, and all 10 are the known reds.
  - Ratchets, run serially: 265 passed. `ruff --select F`, `ruff_gate.py` and the markup check pass. `preflight.sh`, run with a scratch HOME, passes.
- redaction.py: 1441 -> 1450 lines. One code line changed (the class); the other changes are 1 comment line and 8 docstring lines.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
