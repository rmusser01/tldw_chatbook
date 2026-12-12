# llama.cpp transport readiness — TASK-32726

Completed the bounded TLS/prefix readiness follow-up. Start derives one exact readiness target from validated arguments and its frozen child environment. The claim retains that target; the setup pane reuses it rather than reconstructing an HTTP root. Unsupported transport evidence leaves an explicit recovery state, with manual existing-endpoint verification and separate local Stop ownership.

ADR required: no new ADR.
ADR path: [ADR-114](../../../backlog/decisions/114-llamacpp-lab-console-connection-authority.md).
Reason: implement its exact-endpoint and process/connection authority contract; retain [ADR-119](../../../backlog/decisions/119-llamacpp-prompt-cache-snapshot-ownership.md) snapshot exclusions.

## Scope

- Recognizes separate and attached `--api-prefix`, `--ssl-key-file` and `--ssl-cert-file` values, plus their corresponding launch environment entries. Explicit arguments override the same environment setting; repeated transport arguments, incomplete TLS pairs, ambiguous option-looking values, unsupported transport forms and rewritten API suffixes decline automatic verification.
- Automatic prefixes contain only literal letters, digits, slashes, underscores and hyphens, without trailing/repeated slashes. URL escapes and pattern characters require manual recovery. Certificate paths never enter claim metadata, diagnostic output or redacted preview strings.
- Start freezes the child environment before deriving the endpoint. The source worker and snapshot admission receive that same environment, so later process-environment edits cannot change the launched target.
- HTTPS retains normal certificate verification, exact-endpoint credentials and no redirects. Unsupported automatic verification enables the existing endpoint editor. A manually checked endpoint has external-server authority; the original process claim remains the sole Stop authority.
- Remount, late-result and process-death protections remain with the existing connection/lifecycle owners. TLS/custom-prefix snapshot management remains unavailable.

The change touches the existing connection helper, launcher and setup pane, adds focused transport tests, and updates the [Lab guide](../../User_Guide/lab.md#llamacpp-transport-checks) and [provider internals](../../Architecture/llm-providers.md#local-backends-and-managed-servers). No schema, dependency, certificate store or stylesheet was introduced.

## Verification

| Check | Evidence |
| --- | --- |
| Initial baseline | 32 connection/launch tests passed with permitted loopback binds. One existing credential fixture failed because it implicitly selected the default profile repository. |
| Failing-first transport coverage | 24 initial derivation/Start cases failed before implementation; two UI cases reproduced HTTP-root reconstruction; two credential-like argument cases and five route-pattern cases failed before their fixes. |
| Final backend selection | **310 passed**: transport, connection, launch contract, launch preview, GGUF source/lifetime, server lifecycle and snapshot admission. |
| Final transport edge-case rerun | **36 passed**, including real HTTP/TLS fixtures, after ensuring GPU layers `-1` is treated as a value rather than an unknown option. |
| UI selection | **14 passed**, then the two remaining preview cases passed after completing their private-profile fixture arguments. All **16 distinct UI cases** now pass across those runs. Covers production CSS at 80×28 dark and 160×48 light, keyboard recovery, exact owned targets, external authority, preview/copy, current-versus-next drafts and Console handoff. |
| Governance | All **27 design-token/component-pattern checks passed** in the broader run. No CSS changes or rebuild required. |
| Lint/format | All eight changed Python files pass formatting; no new Ruff findings. The existing launcher retains eight baseline findings. |
| Review | Independent review found the route-prefix decoding/pattern issue, then confirmed the conservative fix with 29 focused cases passing. No remaining blockers. |

The broader selection initially recorded 342 passed and four pre-existing preview-fixture failures. One of those failures was independently reproduced in the untouched shared checkout. The affected mounted tests now use the repository's existing `private_profile_test` protocol, and the unmounted credential test receives an explicit temporary profile repository. No production config/recovery behavior was relaxed. The final backend run follows the prefix fix; all 36 transport cases were rerun after the negative-number argument correction. Affected UI reruns follow the fixture fixes. Production recovery captures were then inspected at both terminal sizes; the repeated two-case capture run passed. Captures live temporarily under `/tmp/32726-evidence/`.

Backend command (project virtualenv, isolated checkout):

```bash
python -m pytest -q \
  Tests/LLM_Management/test_llamacpp_transport.py \
  Tests/LLM_Management/test_llamacpp_connection.py \
  Tests/LLM_Management/test_llamacpp_launch_contract.py \
  Tests/LLM_Management/test_llamacpp_launch_preview.py \
  Tests/LLM_Management/test_gguf_server_sources.py \
  Tests/LLM_Management/test_server_lifecycle_resources.py \
  Tests/LLM_Management/test_snapshot_admission.py \
  --tb=short --show-capture=no -p no:cacheprovider
```

UI coverage is in `Tests/UI/test_llamacpp_transport.py`, `test_llamacpp_launch_preview.py` and `test_llamacpp_setup_view.py`. The TLS fixture uses a generated temporary certificate and real loopback sockets: default trust refuses it, an explicit verifying trust context accepts it, and only the exact prefixed health/models routes receive requests. The redirect check verifies even an injected redirect-following client cannot redirect this probe. Existing stale-generation and death tests remain green.

## Evidence boundaries

No full repository sweep or native llama.cpp/model launch was performed. Loopback fixtures qualify Chatbook's HTTP/TLS and target handling, not a runtime build or platform matrix. Ordinary HTTPS uses default trust; this change neither installs certificates nor bypasses verification. A local TLS certificate must match the derived connection hostname/address.

Upstream semantics checked during implementation: [server options](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md), [route registration](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server-http.cpp) and [HTTP path matching](https://github.com/ggml-org/llama.cpp/blob/master/vendor/cpp-httplib/httplib.cpp). These moving references motivated conservative admission; they are not a pinned runtime qualification.

Session logs: `/tmp/32726-final-backend.log`, `/tmp/32726-final-transport.log`, `/tmp/32726-final-ui.log`, `/tmp/32726-final-preview-fix.log`, `/tmp/32726-targeted.log` and `/tmp/32726-lint.json`. Temporary logs are not durable repository artifacts. No commit or publication is part of this ticket.
