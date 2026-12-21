# Research Radar offline release measurements · 20 December 2026

## Reproduce

Run from the Chatbook repository with its development environment installed.

```sh
.venv/bin/python -m pytest -q Tests/Subscriptions/test_radar_release.py -s --tb=short
```

The [fixture](../../../Tests/Subscriptions/test_radar_release.py) prints one JSON record prefixed with `RADAR_RELEASE` per run. It creates a new SQLite database for each model setting and uses an injected UTC clock, scripted arXiv and OpenAlex pages, recording model functions and a notification recorder. No live account, server, network call or paid model is required.

## Observations

| Measure | Models disabled | Models enabled |
| --- | ---: | ---: |
| Time to first useful item, one cold database per setting | 3.436 s | 1.764 s |
| Unique papers after restart and replay | 2 | 2 |
| Alerts for new papers | 2/2 | 2/2 |
| Duplicate alerts during two replay checks | 0 | 0 |
| Unauthorized requests / provider and model calls | 0/7 | 0/12 |
| Briefings published / attempts | 0/3 | 3/3 |
| Rejected fabricated sample fields / submitted | No card calls | 2/2 |
| Unsupported fields presented as exact quotations | No quotations | 0/4 |
| Resolved passage references / displayed references | No references | 4/4 |
| Estimated token ceiling | 0 | 12,353 |
| Estimated cost ceiling at fixture prices | $0 | $0.019121 |

Timing starts immediately before creating the database. It ends when Read returns the expected paper, coverage is partial and both providers have observation records. It includes source setup, list membership, alert setup and the initial check. Python startup, test collection and user input are excluded. These are individual wall-clock observations under concurrent local test load. They cannot establish relative performance or predict network latency.

Both providers first report the same DOI. The second arXiv page returns a transient failure. After one briefing attempt the fixture closes the database, advances the clock five minutes and reopens it. Only the outstanding page is retried. The late paper has an earlier publication date. With models enabled, the first list's next report contains only that paper. The second list still has both. Two replay checks produce neither new reader items nor additional alerts. With models disabled the user can still read both papers. Briefing attempts report the disabled route, leave the watermark unchanged and send no prompt.

The test checks the exact seven discovery requests, model route and call sequence, skips duplicate events and fails if any displayed verified field lacks the expected item, section or exact source substring. The two synthetic analysis responses each contain one real finding and one fabricated sample. Only the finding may appear as a quotation. The four references count one initial finding, one late finding and both findings in the independent list. Free model prose stays labeled unverified. These counts measure matching against known fixture text, not the scientific correctness of generated claims.

## Estimated usage by call

| Enabled run | Reserved or estimated tokens | Estimated USD |
| --- | ---: | ---: |
| Initial card | 993 | 0.001377 |
| First list before restart | 3,340 | 0.005340 |
| Late card | 992 | 0.001376 |
| First list after restart | 3,339 | 0.005339 |
| Second list | 3,689 | 0.005689 |

The fixture counts one input token per UTF-8 byte of system and user text plus 128 framing tokens and the full output limit. It uses hypothetical rates of $1 per million input tokens and $2 per million output tokens. It cross-checks the card estimates against the queue's recorded reservations. Briefing estimates are calculated separately. These figures are neither tokenized usage nor actual charges.

## Boundaries

[ADR-420](../../../backlog/decisions/420-radar-reviewed-evidence.md) describes the Chatbook data and authority boundaries. The sibling `tldw_server` checkout at `204a13724d` passed an offline check of `Research/exporter.py::build_final_package`. It refused an uncited claim and kept a supplied unsupported claim separate from the cited set. The local Report adds SQLite passage coordinates and checks local access when reopened. It does not replace the server exporter or run a second server research pipeline.

## Regression checks

- The [keyboard pilots](../../../Tests/Watchlists/test_radar_dialog.py) passed at **80×24** and **120×38** with production CSS and a mixed RSS and Radar list. Before the fix, New radar occupied columns 72 through 82 on the 80-column screen, and the Feed Items grip could not reopen the list. The exercise uses Tab, Shift+Tab, Enter, section keys, search, arrows, **v** and Escape. It checks preview and save, coverage and original evidence, restored focus and selection after refresh. A delayed detail read completes after navigation without opening over Sources.
- A separate serial run passed all 15 remaining dialog and review tests, including keyboard selection after discard. Changing the selected corpus changes the hypothesis. Withdrawing a pair confirmation invalidates an open draft. Prior note markers remain recognizable.
- All 58 targeted database tests passed, including native and disposable recovery upgrades. A separate group of 66 recovery, approval, owner and layout checks passed. The restore exercise uses a SQLite backup copied over a disposable database, the actual generation binding and storage admission, the startup timer callback, job projection, handler and queue. The app worker host and provider routes are test doubles. It does not exercise a full archive import or contact a provider.
- Before the activation fix the restored profile attempted three calls through recorders. Afterward both the unreviewed and settings-only states made zero requests and retained pending work. A stale approval failed. A changed analysis route prevented an analysis send even after approval. The approved route resumed and pausing blocked a fresh pending job and scheduled check.
- Formatting checks covered the changed code. Ruff and medium-or-higher Bandit comparisons against HEAD found no new findings. The pre-existing Ruff findings in the backup screen and responsive layout tests remain. No dependency or license changes were required.

The wider targeted run used two pytest workers and passed 221 of 225 cases. Reports row mounting, file picker teardown, a missing-file warning timeout and an isolated CSS test profile bootstrap failed. Three passed on the first serial rerun. The export pilot still tore down the picker during a Select mount. The Reports tests now wait for the mounted row and leave the mounted picker through Escape before closing the harness.

The final serial check passed all six cases below. The wider parallel group was not repeated.

```sh
.venv/bin/python -m pytest -q \
  Tests/UI/test_artifacts_screen_reports.py::test_seeded_reports_list_rows_with_open_button \
  Tests/UI/test_artifacts_screen_reports.py::test_export_button_pushes_file_save_dialog \
  Tests/UI/test_artifacts_screen_reports.py::test_play_button_missing_file_warns_through_the_validator \
  Tests/UI/test_design_token_governance.py::test_active_css_extension_is_in_hex_floor \
  Tests/UI/test_artifacts_screen_reports.py::test_opening_old_radar_report_warns_after_correction_without_rewriting \
  Tests/Subscriptions/test_radar_revisions.py::test_reopened_merged_passages_resolve_only_at_bound_version
```
