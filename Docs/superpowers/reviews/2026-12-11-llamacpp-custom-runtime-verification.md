# Custom llama.cpp runtime verification — TASK-32728

2026-12-11 · [ADR-378](../../../backlog/decisions/378-llamacpp-runtime-ownership.md) · [Runtime plan](../plans/2026-12-10-llamacpp-runtime-management.md)

| Acceptance area | Observed behavior |
| --- | --- |
| Registration and recovery | Registration and selection survived repository and Lab recreation. Concurrent writers honored revisions. Malformed and incomplete documents required explicit recovery. Newer documents and the selected generation in a full registry were preserved. |
| Executable evidence | Real fixture children used fixed arguments and a private work directory. Either output pipe could hit its cap. Timeout, cancellation, malformed output and monitor failure produced bounded results. A helper surviving its process leader stopped before releasing the claim. |
| Generation changes | Content replacement, symlink retargeting and a change during spawn-intent publication invalidated the registration. Snapshot v2 restored only with the exact generation, and a retarget during Save preserved the previous snapshot. |
| Process and model ownership | The production worker wrote matching runtime and model claims for a registered launch. Stop and verified process exit retired them. A surviving child kept its model pinned after the launcher exited. Deletion, download publication and backup replacement respected the claims. |
| Lab and privacy | Mounted keyboard checks exercised registration, probing, selection, Start, Stop and unregister. The executable picker kept the path out of recent locations. Portable backup refused capture and restore of runtime-private state. |

## Targeted runs

- Launch, connection transport, snapshots and Lab regressions with temporary localhost sockets. **310 passed.**
- GGUF launch, runtime registry and lifecycle regressions. **142 passed.**
- Registry, probes, lifecycle, model claims, backup inventory and mounted-control fixtures. **92 passed.** The mounted localhost case and two independently reproduced inventory failures were deselected in this run.
- Final mounted runtime controls, including the localhost Start/Stop and Browse privacy cases. **3 passed.** Textual design-token governance. **8 passed.**
- Opt-in probe against the installed Homebrew llama-server on macOS arm64. **9 probe tests passed**, including the native build and device observations. Build **11146 / 7fe450e19** advertised 410 options. Help exceeded the stored option count, and the independent device observation remained available.
- Ruff and diff whitespace checks passed for the changed files.

The native probe used an isolated registry and the existing executable. Model inference and managed release qualification are pending under the later runtime tickets.

## Baseline failures

- Backup inventory's `test_normal_config_and_pure_resolvers_agree` encountered `raw_source_selection_changed` in the test profile, and `test_fresh_process_discovery_imports_no_bootstrap_or_services_and_changes_nothing` rejected an existing package import of `tldw_chatbook.Utils`. Both reproduced in the untouched checkout.
- A broader model-service and backup-publication run reported **433 passed**. The path-validation fixture and deterministic inventory fixture also failed on the untouched baseline.

## Reproduce the feature checks

```sh
python -m pytest -q Tests/LLM_Management/test_llamacpp_runtimes.py \
  Tests/LLM_Management/test_llamacpp_runtime_probe.py \
  Tests/LLM_Management/test_server_lifecycle_resources.py \
  Tests/Model_Artifacts/test_local_server_pins.py \
  Tests/UI/test_llamacpp_runtime_setup.py
```

Set `CHATBOOK_TEST_LLAMA_SERVER` to an explicitly chosen local binary for the opt-in build probe. The mounted Start/Stop test needs permission to bind a temporary loopback listener.
