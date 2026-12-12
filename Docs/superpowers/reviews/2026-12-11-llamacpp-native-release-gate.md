# llama.cpp native release gate — TASK-32732

December 11, 2026 · [ADR-378](../../../backlog/decisions/378-llamacpp-runtime-ownership.md) · [Runtime plan](../plans/2026-12-10-llamacpp-runtime-management.md)

The Lab installed two official llama.cpp builds side by side on macOS 26.5.2
(build 25F84), Apple Silicon arm64. Both served CPU inference for the same
explicit GGUF and settings. After rollback selected b13144, b13145 kept serving
until Stop. A fresh b13144 process completed inference and was adopted in Console.

## Reviewed assets

| Evidence | A | B |
| --- | --- | --- |
| Catalog pin | `b13144-macos-arm64-cpu` | `b13145-macos-arm64-cpu` |
| Runtime reported | `b13144 (279ba5e94)` | `b13145 (efa8709c5)` |
| Source commit | `279ba5e94eafd82b0ef120dcfae8ba09af4ddc12` | `efa8709c5421c9c9303aeab8e3a30efa5534c118` |
| GitHub release and asset IDs | `476641401`, `860306428` | `476669095`, `860393988` |
| Archive | `llama-b13144-bin-macos-arm64.tar.gz` | `llama-b13145-bin-macos-arm64.tar.gz` |
| Archive bytes | 17,269,302 | 17,274,145 |
| Archive SHA-256 | `cdffe6713525ebcd57fa46b0f4cc52d69c9d50a511f4d3dde9d8cd68945e6ced` | `cbc6540d997a89ff2f67c4600d104011d206d85a6f2112380b82a6a902bc109f` |
| Installed bundle fingerprint | `f77e1f80e91d8d6935f21a3473a582040312ea6ab67f68bc508b67948d4dddd0` | `0c71416bbb7821cd6e5d2c38351ae5aea66a3b8c50d6a6af4ca80c572f9b5d05` |

Both archives contain the upstream MIT license and 61 reviewed files, including
18 relative library aliases that Chatbook installs as regular copies. The
18 Mach-O files in each archive target macOS arm64 with a declared minimum of
13.3. Loader-relative references resolve to reviewed siblings. The two builds
share the launcher stub SHA-256 `4f93ed7028b726f0df2db407d81621d939c7afff92625abd48ae1bba8f74bed6`.
Four library hashes differ, including the server implementation. The catalog
fingerprints cover the full bundles. Verification matches the pinned SHA-256
values. Publisher signatures remain unverified.
[b13144 upstream release](https://github.com/ggml-org/llama.cpp/releases/tag/b13144) ·
[b13145 upstream release](https://github.com/ggml-org/llama.cpp/releases/tag/b13145) ·
[b13145 official download check](2026-12-11-llamacpp-pinned-install-verification.md)

## Native results

The model was `stories260K-f32.gguf` (1,185,376 bytes) at revision
`0724641ef52d46f564590e6121ceaa22dc97e5d0`, SHA-256
`270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d`.
The Lab observed CPU compute, 512 context tokens, one slot, two generation and
batch threads, batch and microbatch sizes of 64, f16 K/V cache and Flash Attention
off. Both managed builds produced the same effective settings SHA-256
`abe11b6036fee7cc107a534f9d4f0a92b5c4dc21403516ed292605cf4f553694`.
Launch set GPU layers to zero, disabled fit and projector loading, and selected
device `none`. [Pinned test model](https://huggingface.co/ggml-org-dev/test-model-stories260K/tree/0724641ef52d46f564590e6121ceaa22dc97e5d0)

| OS / architecture / backend | Runtime and model | Gate result |
| --- | --- | --- |
| macOS 26.5.2 (25F84) / arm64 / CPU | Managed b13144, `stories260K-f32.gguf`, settings above | **Passed.** Installed, verified health and the exact `chatbook-llamacpp` alias, recorded an inference receipt, adopted the session endpoint, and stopped. Repeated inference and adoption with a fresh process after rollback. |
| macOS 26.5.2 (25F84) / arm64 / CPU | Managed b13145, same GGUF and settings | **Passed.** Installed beside b13144, recorded an inference receipt and adopted the session endpoint. Confirmed b13145 still answered on its own endpoint after selecting b13144 for the next Start. |
| macOS 26.5.2 (25F84) / arm64 / CPU | Custom registration of the reviewed b13144 executable and its sibling libraries, same GGUF and settings | **Passed.** Registered the external file from the Lab, started it and qualified a real completion with `--verbosity 4`. Stopped the exact child. |
| macOS 26.5.2 (25F84) / arm64 / CPU | b13145 staged archive with one byte changed | **Expected failure.** SHA-256 verification refused publication. b13144 remained selected and held its qualifying receipt. |
| macOS 26.5.2 (25F84) / arm64 / CPU | Managed b13145 with an invalid launch option, same selected GGUF | **Expected failure.** The native process exited nonzero. No ready target or receipt was published. Lab rollback selected qualified b13144. |
| macOS 26.5.2 (25F84) / arm64 / CPU | Managed b13145 with an injected monitor failure after readiness | **Passed recovery.** Both deletes were refused while the child was live, including after the monitor exited. Exact Stop closed the child and pipes and cleared both claim records. b13145 remained protected by rollback history. An independent b13144 server stayed healthy through Stop. |
| macOS / arm64 / Metal | Both catalog builds, any GGUF | **Not run.** |
| Other macOS versions / arm64 / CPU | Both catalog builds, any GGUF | **Not run.** macOS 13.3 is the package's declared minimum. |
| Linux / x86_64 / CPU | Any build and GGUF | **Not run.** |
| Windows / x86_64 / CPU | Any build and GGUF | **Not run.** Native pipe, cancellation, stubborn-child, locking and ACL behavior remain unqualified. |

The test used owned loopback endpoints and disposable profile, runtime and model
stores. It used the Lab's normal install path with a local copy at the transfer
boundary, including the expected corrupt transfer. Separate online install runs
fetched and validated both pins through the production GitHub transport. The
older external-binary smoke also verified a b13145 loopback completion and Stop.
Console adoption set the exact provider, alias and endpoint for the active
session. The seeded provider defaults matched their initial values.

After Stop, **Forget history…** released the test's rollback retention and the
Lab deleted only the exact unused b13145 installation. The b13144 installation
and external executable were still present. The managed GGUF copy could then be
deleted, and the source GGUF still matched its original hash.

## Reproduce

On macOS arm64, save the two upstream archives above under their published
names in a local directory. Select the fixture GGUF from the pinned revision.
Run from the Chatbook checkout with the project's test dependencies installed.

```sh
ARCHIVES=/path/to/reviewed-archives
GGUF=/path/to/stories260K-f32.gguf

CHATBOOK_TEST_RUNTIME_LIVE=1 \
  CHATBOOK_TEST_RUNTIME_A=b13144-macos-arm64-cpu \
  CHATBOOK_TEST_RUNTIME_B=b13145-macos-arm64-cpu \
  CHATBOOK_TEST_RUNTIME_ARCHIVES="$ARCHIVES" \
  CHATBOOK_TEST_LLAMA_MODEL="$GGUF" \
  CHATBOOK_TEST_LLAMA_MODEL_SHA256=270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d \
  .venv/bin/python -m pytest -q -rs --capture=tee-sys \
  Tests/LLM_Management/test_llamacpp_runtime_live.py
```

Qualification requires one passing test and zero skips. Omitted opt-in skips
the native gate during ordinary fixture runs. The opt-in fails if required
assets are missing, changed, or unsupported. Loopback sockets must be available.

To exercise production acquisition separately, run the following command once
with each reviewed pin ID. It needs access to the public GitHub release endpoints.

```sh
CHATBOOK_TEST_INSTALL_LLAMA_RELEASE=b13144-macos-arm64-cpu \
  .venv/bin/python -m pytest -q -rs --capture=tee-sys \
  Tests/LLM_Management/test_llamacpp_runtime_install.py::test_opt_in_official_release_install
```

## Regression and distribution checks

- The final native gate passed in 44 seconds with zero skips. During bring-up,
  an early selection query hit a busy registry and a return to the Lab hit a
  screen remount. The harness now waits for the mounted controls and current
  registry revision. A run without opt-in produced the expected skip. An opted-in
  run with a missing pin failed before starting a child.
- 122 focused bundle, download, install, qualification and retention tests passed.
- 33 pipe diagnostics and serving-process lifecycle tests passed.
- 30 mounted Lab, handoff and design-token checks passed across the targeted
  run and a focused rerun with loopback access.
- The older opt-in b13145 smoke and both production network installs passed.
- The wheel and source distribution passed `Packaging/check_manifest.py`.
  Both embedded the byte-identical two-entry catalog.
- Scoped Ruff lint and format checks, the repository lint ratchet and
  `git diff --check` passed.
