# llama.cpp Lab fitting verification

December 11, 2026 · [TASK-32745](../../../backlog/tasks/task-32745%20-%20Add-capability-gated-llama.cpp-launch-fitting-and-effective-settings.md) · [ADR-390](../../../backlog/decisions/390-llamacpp-launch-fit-and-profile-comparison.md)

## Mounted native acceptance

The Lab ran on macOS 26.5.2 arm64 with the reviewed b13144 bundle
(`279ba5e94eafd82b0ef120dcfae8ba09af4ddc12`) and the managed
`stories260K-f32.gguf` fixture. The test supplied a verified local copy of
the official archive at the transport boundary. The production installer
checked, extracted, and published the complete bundle. The model SHA-256
was `270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d`.
[Runtime and asset pins](2026-12-11-llamacpp-native-release-gate.md)

| Check | Observed |
| --- | --- |
| Fit request | Selected checked Metal device, one slot, 512-token minimum context, 1,024 MiB headroom, two threads, logical and physical batch 64, f16 K/V, Flash Attention off. Context and GPU layers were automatic. |
| Effective settings | Native fitting succeeded without placement adjustments. It reported 2,048 tokens for total and per-slot context, one slot, six offloaded layers, and Metal placement. The panel showed these separately from the requested values. |
| Serving | A real completion produced tokens in the owned child. |
| Prompt cache | The Lab reached verified compatibility, committed a snapshot from the idle slot, and restored it after confirmation. The saved row matched the live launch. |
| Cleanup and Manual | The fitted process exited and its evidence cleared. A second Start with Manual captured fit off. Both children were reaped, both claim stores were clear, and the model digest, saved profiles, and Console settings matched their starting values. |

The mounted native test passed in 36 seconds with zero skips. The standalone
production executable check returned the full Metal selector evidence within
its existing bounds. In the mounted test, Metal device discovery exceeded
the production five-second per-child deadline even though version and help
completed. The mounted gate therefore uses a test-only 15-second per-child
and 45-second overall check budget. Subprocesses, output caps, source
validation and cancellation remain real. Production deadlines are covered
by the separate targeted probe tests. [Capability verification](2026-12-11-llamacpp-runtime-capability-verification.md)

## Reproduce

Use the reviewed official archive and exact GGUF in a test checkout with
private loopback and Metal available. Choose the selector returned by the
local runtime.

```sh
CHATBOOK_TEST_LLAMA_FIT_LIVE=1 \
  CHATBOOK_TEST_LLAMA_RELEASE_ARCHIVE=/path/to/llama-b13144-bin-macos-arm64.tar.gz \
  CHATBOOK_TEST_LLAMA_MODEL=/path/to/stories260K-f32.gguf \
  CHATBOOK_TEST_LLAMA_DEVICE=MTL0 \
  .venv/bin/python -m pytest -q -rs --capture=tee-sys \
  Tests/UI/test_llamacpp_fit.py::test_native_lab_fit_and_snapshot_eligibility
```

## Regression coverage

The targeted tests cover verified flag forms, conflicting options and
environment settings, source and runtime changes, shared-memory and
per-device presentation, OOM without retry, cancellation before spawn and
snapshot publication, changed or missing compatibility evidence, and mounted
control invalidation. [Implementation plan](../plans/2026-12-11-llamacpp-launch-fit-and-profile-comparison.md#track-a--fit-and-effective-settings)
