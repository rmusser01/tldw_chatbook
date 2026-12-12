# Verified llama.cpp release installation — TASK-32730

December 11, 2026 · [ADR-378](../../../backlog/decisions/378-llamacpp-runtime-ownership.md) · [Runtime plan](../plans/2026-12-10-llamacpp-runtime-management.md)

## Official asset and native install

| Evidence | Observed |
| --- | --- |
| Source | `ggml-org/llama.cpp`, tag `b13145`, release 476669095, asset 860393988 |
| Peeled source commit | `efa8709c5421c9c9303aeab8e3a30efa5534c118` |
| Archive | `llama-b13145-bin-macos-arm64.tar.gz`, 17,274,145 bytes |
| Archive SHA-256 | `cbc6540d997a89ff2f67c4600d104011d206d85a6f2112380b82a6a902bc109f` |
| Bundle SHA-256 | `0c71416bbb7821cd6e5d2c38351ae5aea66a3b8c50d6a6af4ca80c572f9b5d05` |
| Executable SHA-256 | `4f93ed7028b726f0df2db407d81621d939c7afff92625abd48ae1bba8f74bed6` |
| Layout | One archive root with 61 reviewed members. The installed bundle includes 18 aliases copied as regular files, 92,924,582 payload bytes, and the upstream MIT license. |
| Native dependency review | ARM64 Mach-O server and libraries report minimum macOS 13.3. Loader-relative dependencies resolve to reviewed sibling files. System framework and dylib imports are recorded in the pin. CPU and Metal libraries are present. |
| Native result | On macOS 26.5.2 arm64, the production installer downloaded and verified the official archive, committed the side-by-side bundle, and left the next Start selection unset. A separate executable check reported `b13145 (efa8709c5)` and usable help. |
| Verification label | Matches Chatbook's pinned SHA-256. Publisher signature unverified. Model qualification pending. |

[Upstream release](https://github.com/ggml-org/llama.cpp/releases/tag/b13145) · [Asset API endpoint](https://api.github.com/repos/ggml-org/llama.cpp/releases/assets/860393988)

The first native test run stopped at the configuration guard because the fixture
redirected the collection-time profile. The isolated bootstrap profile runs the
real egress and storage guards together. The first successful native install
also showed that the executable reports `1.1.1-dev` in its version line. A
regression test covers that suffix, and the live retry recognized the build.

## Verification

- Transfer fixtures covered direct responses and GitHub CDN redirects, route and provenance drift, duplicate JSON fields, no credentials or URL leakage, cancellation, byte bounds, truncation and disk-full errors.
- Bundle and transaction fixtures covered unsafe archive entries, alias chains and expansion limits, cancellation before commit, no-space and corruption, side-by-side repair, retry without a process claim, a competing installer, and recovery on both sides of directory rename and registry publication. Recovery preserved unrecognized files within both staging and an orphan bundle. A changed library fenced the installed generation. An unchanged generation remained reusable with a live runtime pin.
- The mounted Lab exercised consent, byte progress, cancellation and retry, an explicit next Start selection, and navigation during installation. Launch tests captured the exact verified executable, working directory and admitted environment. Managed Start asks for absolute expert file paths and refuses options that invoke external programs.
- The sdist and wheel passed the packaging validator. The wheel's catalog matched the reviewed catalog byte for byte.

### Check results

- 430 targeted backend cases passed across runs. The default sandbox blocked 13 loopback fixtures with `EPERM`. All passed in a scoped loopback rerun, which also reran four passing stream tests. Two opt-in cases were deselected from this run. The official install opt-in passed separately. An earlier managed Start fixture reported a private-storage error during setup. The fixture passed in isolation and in both subsequent combined runs.
- 49 targeted UI, preview and CSS cases passed across runs. The Start/Stop fixture needed loopback access. The CSS guard passed after regenerating the missing runtime-controls rules. The three new mounted installer cases passed again on the final backend.
- The F-rule and Ruff ratchet gates, new-module formatting checks, and `git diff --check` passed.

## Reproduce the official install

```sh
CHATBOOK_TEST_INSTALL_LLAMA_RELEASE=b13145-macos-arm64-cpu \
  .venv/bin/python -m pytest -q -s \
  Tests/LLM_Management/test_llamacpp_runtime_install.py::test_opt_in_official_release_install
```

This test uses a temporary runtime store and public GitHub requests. Native
model inference and the supported-lane gate belong to TASK-32732.
