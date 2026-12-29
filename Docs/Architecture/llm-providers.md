# LLM provider layer

This document describes how chat requests reach providers: the `chat_api_call` dispatch seam (there is **no** `chat_with_provider()` — see gotchas), the per-provider handlers and their payload surgery, streaming shapes, the error taxonomy, usage accounting, model capabilities, the model-catalog auto-refresh, and local backends.

## Authoritative files

| File | Role |
| --- | --- |
| `Chat/Chat_Functions.py` | THE dispatcher: `API_CALL_HANDLERS` (endpoint → handler map), `chat_api_call()`, `PROVIDER_PARAM_MAP`, `chat_reply_text()` |
| `Provider_Contract/__init__.py` | The `ChatAPIError` hierarchy (`ChatAuthenticationError`, `ChatRateLimitError`, `ChatBadRequestError`, `ChatProviderError`, …). The package also holds provider continuations, the endpoint contract, sampling parameters and thinking blocks, and imports none of Chat, DB, Agents, LLM_Calls or the UI (TASK-36944.1). The old `Chat.Chat_Deps`, `Chat.provider_continuation`, `Chat.provider_endpoint_contract`, `Chat.provider_setup_facts` and `Chat.thinking_blocks` paths are aliases of these modules |
| `provider_registry.py` (package root) | Single source of provider identity and engine-preset data (`ProviderRecord`, `ALL_RECORDS`, `RECORDS_BY_KEY`, `ENGINE_RECORDS`; ADR-179). Stdlib-only leaf module so `config.py` can import it |
| `LLM_Calls/hosted_provider_engine.py` | Generic strict Chat-Completions engine: `build_hosted_chat_handler(record)` builds one handler per preset record (resolve, payload, transport, response layers) |
| `LLM_Calls/LLM_API_Calls.py` | Hosted provider handlers, one `chat_with_<provider>()` each; `get_openai_embeddings()` |
| `LLM_Calls/LLM_API_Calls_Local.py` | Local/self-hosted handlers over a shared OpenAI-compatible engine |
| `LLM_Calls/hosted_chat.py` + `hosted_chat_streaming.py` | Provider-neutral hosted transport and SSE handling shared by the strict adapters |
| `LLM_Calls/moonshot.py`, `zai.py`, `qwencloud*.py` | Strict Chat-Completions adapter-policy modules |
| `LLM_Calls/pricing_catalog.py` | Per-model $/Mtok pricing for the Console cost ticker |
| `Chat/usage_recorder.py` | Context-scoped token-usage recording seam |
| `Chat/console_context_window.py` | Bounded context-window, template and tool-capability reads (`read_local_reasoning_metadata`) |
| `tldw_chatbook/model_capabilities.py` | Package-root capability detection: vision, context windows, thinking/sampling predicates |
| `LLM_Provider_Catalog/` | Model list discovery + auto-refresh (ADR-020) |
| `Event_Handlers/LLM_Management_Events/` | Managed local-server lifecycle (per-backend modules + `server_lifecycle.py`) |

## Dispatch seam

There is no unified `chat_with_provider()`. Every caller goes through `chat_api_call(api_endpoint, messages_payload, …)`:

1. The endpoint is lowercased; a metrics attempt is logged with a redacted, cardinality-bounded label.
2. `API_CALL_HANDLERS` resolves the handler; unknown endpoints raise `ValueError` listing valid ones.
3. Ephemeral project-instruction origin tags are stripped per endpoint (preserved only for the endpoints that group them).
4. Generic params are derived from `chat_api_call`'s **own signature** (so the map cannot drift from the signature) and projected per provider via `PROVIDER_PARAM_MAP` (e.g. QwenCloud's `messages_payload` → `input_data`).
5. The handler executes and returns one of: a string, a normalized response dict, or an SSE generator.
6. **Dict responses pass through unchanged** — normalizing to strings here broke the Console gateway's tool-call/finish-reason/usage parsing.
7. Usage accounting runs against dict/string results through the active usage recorder (OpenAI-style token names win over provider names; absent usage falls back to ~4-chars/token estimates, with base64 image parts excluded). Accounting is wrapped — it must never break a call.
8. Errors map into the `ChatAPIError` taxonomy (below).

### Provider registry and engine presets (ADR-179)

`provider_registry.py` holds one frozen `ProviderRecord` per provider (`ALL_RECORDS`, 56 records at `2b296e60b3`; `RECORDS_BY_KEY` also maps the legacy spellings in `ALIASES`, e.g. `mistralai`, `local_vllm`). Identity fields (key, `[providers]` config key, display name, cloud/local classification, env-var candidates, default base URL, native-tools and auto-refresh flags) cover every provider; parity tests in `Tests/test_provider_registry.py` compare them with `config.py`, the readiness sets and the other hand-kept lists. Behavior never lives in a record.

Records with `engine_driven` set (`ENGINE_RECORDS`) are *presets*: their preset fields (`settings_defaults`, `payload_flags`, `auth_scheme`, `base_url_suffix`, `reasoning_effort*`, `thinking_toggle_models`, `extra_body_fields`, `response_allowances`) drive the shared engine, so a preset provider has no `chat_with_<provider>()` function. `API_CALL_HANDLERS` registers each as `_LazyHostedChatHandler(<RECORD>)` (`Chat/Chat_Functions.py`), which imports the engine on first call so it stays off the UI-ready import budget, and `PROVIDER_PARAM_MAP` points the key at the shared `ENGINE_PROVIDER_PARAM_MAP`. The `custom-hosted` key is the same engine over user-registered custom endpoints (`[console] custom_endpoints_use_engine`, default on); those use the `bearer_optional` auth scheme so keyless endpoints execute. `moonshot`, `zai` and `qwencloud` are registry records but keep their own adapter modules (ADR-063).

Adding an OpenAI-compatible hosted provider is its record plus its `[api_settings.<key>]` template section (TASK-36946.3): dispatch, readiness, labels, continuation, the native-tools and auto-refresh lists, the setup form's key-page fallback and the `[providers]` model list (`seed_models`) derive from the record, and a per-account host (`base_url_required`) carries its setup and readiness wording in the record's `base_url_*` fields. The template's byte pin leaves preset sections out (with the comment lines above their header); `test_engine_preset_sections_mirror_their_records` checks each against its record (ADR-179 Consequences). No existing test needs an edit, though a real preset still gets its own behaviour tests and a User Guide provider row.

### Credential precedence (differs by resolver)

| Resolver | Order | Where |
| --- | --- | --- |
| Engine presets | explicit, then a recorded `credential_source`; with none recorded, **stored** `api_key`, then env | `LLM_Calls/hosted_provider_engine.py::_resolve_api_key`, through readiness's `Chat/provider_readiness.py::resolve_provider_credential` |
| `moonshot.py`, `zai.py`, `qwencloud.py` | explicit, then **stored**, then env | `moonshot.py::_resolve_api_key`, `zai.py::_resolve_api_key`, `qwencloud.py::resolve_qwencloud_api_key` |
| Custom-endpoint registry | the entry's `api_key_env` variable, then its stored `api_key` | `Chat/custom_endpoint_registry.py::resolve_entry_credential` (ADR-343) |
| Custom OpenAI API 1 and 2 (`custom`, `custom_2` slots) | explicit, then readiness's resolver over the slot; with neither the send is keyless, as readiness says (TASK-41523). For slot 2, `load_settings` copies the legacy `[API] custom_openai2_api_key` into the slot's `api_key` while the slot records no `credential_source`, holds no key of its own (a still-encrypted one included, which keeps readiness at "still encrypted") and its `api_key_env_var` variable is unset, and lists `custom_2` in `legacy_api_key_providers`; readiness, Settings, Console, Dreams and ingest analysis then all read that one key, and a Settings save that keeps the stored key writes it into the slot (TASK-41710) | `LLM_API_Calls_Local.py::chat_with_custom_openai`, `chat_with_custom_openai_2`, through `Chat/provider_readiness.py::resolve_provider_credential`; `Utils/legacy_custom_2_endpoint.py::bridge_legacy_custom_2_api_key` |

Registry entry credentials end at none when neither source supplies a key. The
gateway preserves that keyless decision through health checks and chat dispatch;
a credential from the ordinary family slot never follows the entry's URL. Family
readiness contributes capabilities, while entry-owned ciphertext still blocks.

Engine presets follow [ADR-012](../../backlog/decisions/012-provider-credential-settings-boundary.md) (TASK-36941.3):

- A key the caller passes wins. Console passes the key readiness resolved.
- Otherwise a recorded `credential_source` decides, as its 2026-10-17 amendment (TASK-33641.11) specifies: `"none"` sends no key, `"stored"` sends only the table's `api_key`, and `"environment"` sends only the variable the table's `api_key_env_var` names.
- With no source recorded, the stored `api_key` outranks the environment variable (its 2026-09-19 amendment). The variable is the one the table's `api_key_env_var` names, or the preset's own variable when the table names none.
- Only that one variable is read. The engine no longer falls back to the preset's variable when a table-named variable is unset, and `"environment"` with no `api_key_env_var` sends no key.
- The engine resolves through readiness's own resolver, so readiness reports the key a send spends, with one exception below.
- A present-but-unusable stored key (a placeholder, an empty value, or a key still encrypted) fails closed when the source reads it: no source recorded, or `"stored"`. Readiness instead skips that key. So with no source recorded and the variable exported, readiness reports Ready via the variable and a Console send spends it, but an engine call with no caller key (a catalog refresh, or `chat_api_call` without a key) raises `api_settings.<provider>.api_key is invalid`. This is deliberate: a placeholder the user typed is surfaced, never silently shadowed.

Custom endpoints keep ADR-343's order by the owner's 2026-10-26 decision. That variable is one the user named on the entry, not a provider default.

### Base-URL overrides and the endpoint contract

One checker decides every configured or pinned endpoint: `Provider_Contract/provider_endpoint_contract.py` (`resolve_provider_endpoint`, `endpoint_refusal`). Console's readiness and send, Make default, the Settings save, project identity and every adapter's own check (gotcha 6) call it, so they accept and refuse the same values. Host and shape rules come first and apply to every provider: no hexadecimal, octal or short IPv4 host, IDN, leading-hyphen label, user info, zone id, query or fragment. The path is then read per provider. Engine presets and Z.ai take the path as their API base, unless it names a route (below), which is refused as for a cloud key (TASK-42020); local adapters use the generic `/v1` suffix rule. A first-party cloud provider's key (the registry's non-engine cloud records: OpenAI, Anthropic, Cohere, Google, Hugging Face, Groq, OpenRouter, DeepSeek, Mistral and `mistralai`, Moonshot, QwenCloud) uses the generic rule for a path whose `v1` is last; a path that rule calls ambiguous (a `v1` that is not last) or an origin (no `v1` at all, TASK-41704) is read as the API base, as custom-hosted reads one, unless it names a route (`/responses`, `/chat`, `/embeddings`, a legacy `/completions`, or `/chat/completions` with more after it). That accepts gateway bases such as a Cloudflare AI Gateway `https://gateway.ai.cloudflare.com/v1/<account>/<gateway>/openai` or DeepInfra's `/v1/openai` (TASK-41700, owner decision 2026-11-18). A native adapter's own route is refused for its key whatever the path, because the adapter appends it to the base: Anthropic's `/messages` and legacy `/complete`, Cohere's `/chat`, and any Google segment with `:generateContent` or `:streamGenerateContent` (review r16cu-rev2). Every route refusal, native or generic, reads `ENDPOINT_ROUTE_REFUSAL` ("Endpoint path names a request route; enter the API base."); a genuinely ambiguous path keeps "Endpoint path has ambiguous API suffixes." (review r16cu-rev3). Console pins a cloud provider's base unchanged, and each adapter appends its own route (`/chat/completions`, Anthropic's `/messages`, Cohere's `/v2/chat`, Google's `/models/<model>:generateContent`). The Settings save writes such a base unchanged, dropping a pasted `/chat/completions` or `/models`: Google's own `.../v1beta` and a gateway's `.../gemini/v1beta` are no longer saved with `/v1` appended (TASK-41704), and a route with no `v1` before it (`https://api.openai.com/responses`) is refused (TASK-41727). On the provider's own host (the registry default's, plus QwenCloud's China host `dashscope.aliyuncs.com` and Cohere's old host `api.cohere.ai`, `_V1_APPENDED_OTHER_HOSTS`, TASK-42153), a path that is a prefix of the documented path, the bare host included, reads as that path: `https://api.groq.com` and `https://api.groq.com/openai` are `/openai/v1`, `https://openrouter.ai` is `/api/v1`, QwenCloud's China bare host is `/compatible-mode/v1` on that host, Google's bare host is `/v1beta`, OpenAI's is `/v1`, and DeepSeek's and Cohere's stay bare, their documented bases (reviews r17cu-rev1 and r17cu-rev2). On any other host a bare host reads as `<host>/v1`, a proxy under DeepSeek's key included, except under Cohere (`_BARE_BASE_ANY_HOST_KEYS`: its adapter appends `/v2/chat`), where the bare host is the base. A path whose `v1` is last resolves as before, except the shapes an earlier version saved with `/v1` appended (`_V1_APPENDED_PATHS`, TASK-42002, owner decision 2026-11-19 "Migrate on load"): on the provider's own host, Google's `.../v1beta/v1` reads as `.../v1beta`, Cohere's `https://api.cohere.com/v1` as the bare host, and Groq's, OpenRouter's and QwenCloud's `<host>/v1` as `/openai/v1`, `/api/v1` and `/compatible-mode/v1`; so do QwenCloud's China host `dashscope.aliyuncs.com` and Cohere's old host `api.cohere.ai`, with the documented path on the host typed (`_V1_APPENDED_OTHER_HOSTS`, TASK-42153, owner decision 2026-11-21); each is followed by any tail the reading drops (a pasted `/chat/completions` or `/models`, and QwenCloud's `/responses`; QwenCloud's `/v1/models` still reaches its `/models` refusal, review r18-rev1). A save writes that base (TASK-42019), and config migration 2 (`config._migrate_v1_appended_provider_bases`, with its own frozen copy of these shapes, because config is kernel and may not import the contract; a parity test pins it to `v1_appended_documented_base`) rewrites a saved `api_base_url` spelled as a save wrote it (the provider's own host, a typed port kept, a tail included) to what a save writes, once on load (a spelling no save wrote, such as an upper-case host, a trailing slash or a leading-zero port, is rewritten only by the next Settings save that changes one of that provider's fields, the Endpoint included; a save with nothing changed writes nothing), which changes those configs' project-instruction keys (they hash the stored value) once. Config migration 3 (the same function over `config._V1_APPENDED_OTHER_HOSTS`, TASK-42153) does the same on those two hosts; it is a new schema version (2 -> 3, the template stamped 3) because a config already at 2, stamped by migration 2's boot write or created from the v2 template, never runs migration 2 again. The boot step (`migrate_config_file_if_needed`) takes the config lock and re-reads the file only when that load found a change beyond the version stamp; a file with nothing to rewrite keeps its old stamp and is migrated in memory on each load. Google's `/v1`, OpenAI's `/v1` and every gateway or foreign host (another QwenCloud region's included) are never rewritten. QwenCloud's adapter strips its own trailing `/responses` from a pasted endpoint (`normalize_qwencloud_base_url`), so the contract reads the base before it for `qwencloud` too, and Console, Settings and the adapter decide alike (TASK-41722). The adapter refuses a base ending in `/models` before that strip, so the contract refuses one for `qwencloud` with the route refusal rather than dropping it as a pasted `/models` (TASK-42021).

### Implemented providers

Hosted (bespoke handlers): openai, anthropic, cohere, groq, openrouter, deepseek, mistral(+`mistralai`), google, huggingface, moonshot, zai, qwencloud. Hosted (engine presets): every `ENGINE_RECORDS` entry (33, e.g. databricks, together, fireworks, cerebras, and `custom-hosted`). Local/self-hosted: llama_cpp, strata, polystrata, koboldcpp, oobabooga, tabbyapi, vllm, local-llm (llamafile), ollama, aphrodite, custom-openai-api(+`-2`), mlx_lm — plus `local_*` aliases onto the same handlers.

## Handler internals (OpenAI as the reference)

- Config overlay: legacy `[openai_api]` + canonical `[api_settings.openai]`, with only `api_key`/`api_base_url` overlaid from canonical; a missing key raises `ChatConfigurationError`.
- Param resolution: arg > config > default.
- API selection: reasoning params switch the Responses API (`/responses`, payload key `input`). GPT-5.6 with absent/`none` effort uses Chat Completions unless a nonblank summary/verbosity control is present. Exact unprefixed `gpt-6-luna` (case/outer whitespace normalized) also uses Chat Completions for explicit `none` effort and a nonempty list consisting entirely of canonical nested function tools with object parameter schemas; it forwards `reasoning_effort=none`, unchanged tools/choice/history and `max_completion_tokens`. Summary/verbosity presence (including summary `none`) still selects Responses. Empty/no tools, plain/fenced Luna calls, other IDs and absent/non-`none` effort retain their existing routing. This follows the [Luna model contract](https://developers.openai.com/api/docs/models/gpt-6-luna), which restricts Chat function calling to `none`; sampling remains a separate capability fact.
- OpenAI Responses native tools (TASK-48301, ADR-425): `LLM_Calls/openai_protocol.py` translates canonical nested Chat function tools and `tool_choice` into flat Responses shapes without mutating caller dicts, converts assistant `tool_calls` and `role="tool"` turns into `function_call` / `function_call_output` input items, extracts `function_call` output items and `reasoning` summaries in `_normalize_openai_responses_payload`, and translates streaming `response.output_item.added`, `response.function_call_arguments.{delta,done}`, `response.output_item.done`, `response.reasoning_summary_text.delta`, and `response.{completed,incomplete}` events into canonical Chat SSE chunks with `finish_reason="tool_calls"` / `"length"` / `"stop"` and usage recording. The narrow GPT-5.6 / `gpt-6-luna` (`effort=none`) Chat Completions path stays unchanged.
- Anthropic signed thinking replay (TASK-48302, ADR-425): `LLM_Calls/anthropic_thinking.py` captures signed `thinking` (with `signature`) and `redacted_thinking` blocks during streaming (`AnthropicStreamThinkingTracker`) and non-streaming responses, carries them on the first `tool_calls` fragment via `_PRESERVED_FRAGMENT_EXTRAS` (`anthropic_thinking_blocks`), replays them verbatim before `text` and `tool_use` blocks on subsequent Anthropic rounds, emits visible `thinking` text as `reasoning_content` deltas (never signatures or `redacted_thinking` blobs), and strips `anthropic_thinking_blocks` on cross-provider switches to OpenAI or DeepSeek.
- `tldw_server` local-agent LLM gateway (TASK-48300, ADR-425): `LLM_Calls/tldw_server_gateway.py` registers first-class provider `tldw_server` (`provider_registry.py::TLDW_SERVER`, `Chat/Chat_Functions.py`), resolving `[tldw_api] base_url` and OS-keyring credentials via `runtime_policy/server_credentials.py` (`X-API-KEY` or Bearer, refusing 3xx redirects and `enc:` ciphertext), routing Claude/DeepSeek/OpenAI models with explicit `api_provider` to `<base_url>/api/v1/chat/completions`, discovering server-enabled models through `ServerLLMProviderCatalogService`, and preserving local workspace tool execution.
- DeepSeek discovery, cache usage, OS keyring default, and cooldown failover (TASK-48304, ADR-425): `DEEPSEEK` enables `auto_refresh=True` and joins `AUTO_REFRESH_PROVIDER_LIST_KEYS`; `Chat/provider_usage.py::ProviderUsage.from_provider_payload` normalizes DeepSeek's top-level `prompt_cache_hit_tokens` / `prompt_cache_miss_tokens` disjointly; `LLM_Calls/provider_credentials_and_cooldown.py` stores direct provider API keys in the OS keyring by default (returning a `keyring:<provider>` config sentinel, refusing silent plaintext downgrade without explicit opt-in, preserving env-var precedence) and provides `RouteCooldownRegistry` for per-route 429/quota-exhaustion cooldown tracking and rotation.
- Native OAuth subscriptions & gateway failover (TASK-48303, ADR-425): `LLM_Calls/oauth_subscriptions.py` implements PKCE (S256) and RFC 8628 device-code login for Claude (`claude`) and ChatGPT/Codex (`chatgpt`), fail-closed OS keyring token persistence (`OAuthKeyringStore`), single-flight atomic refresh-token rotation (`OAuthTokenManager`) with explicit read-only fallback to `anthropic_subscription.read_claude_code_credential()`, and `OAuthGatewayFailoverController` for automatic 429/quota failover to `tldw_server` with visible transcript notices and cooldowns.
- Capability gating via `model_capabilities` predicates: reasoning families drop `temperature`/`top_p`; models that require it swap `max_tokens` → `max_completion_tokens`.
- Prompt caching: `prompt_cache_key` on canonical OpenAI; Anthropic-side `cache_control` with degrade-retry including a 1-hour TTL tier.
  For applied nonempty Console mix-ins, `PreparedConsoleRequest` derives a private clean-history end from retained semantic ownership after windowing. `PreparedProviderRequest.cache_boundary` binds its adapter-input index to an ephemeral, representation-hidden fingerprint after system extraction/private-key stripping. The gateway forwards it only to Anthropic. The adapter verifies the exact input and maps the source end through tool-result/project-guidance coalescing and multimodal conversion; stale, empty or lossy ends omit the optional marker and emit the body-free `anthropic_clean_history_cache_unavailable` counter. Existing system/tool/active-tail markers, enable switches, TTL and degrade retry remain authoritative; history consumes only a free fourth breakpoint. Empty/all-off attempts add no boundary or wire field.
  OpenAI keeps automatic prefix caching and its opt-in stable system/tool-derived `prompt_cache_key`; mix-in bodies never enter that key. This client has no declared model/endpoint capability for explicit history breakpoints, so the gateway records the body-free `console_clean_history_cache_unavailable` status counter and sends no speculative cache options (including to custom endpoints). Official OpenAI support for newer models does not itself declare support in this client.
- Streaming: handlers yield provider-shaped SSE `data:` lines; errors mid-stream are yielded as `data: {"error": …}` events; the `[DONE]` sentinel stays out of `finally` so a consumer's `GeneratorExit` (Console Stop) cannot skip cleanup. `stream_options.include_usage` is added with a 400-retry that drops it for providers that reject it.
- The Cohere v2 adapter completes only after `message-end`. A failed read or premature EOF propagates a provider error after any delivered text. Stream diagnostics record fragment counts. Stopping Anthropic, Cohere, Google or Hugging Face before the first chunk closes the already-open HTTP response.
- Non-streaming: urllib3 `Retry` (429/5xx, POST allowed) on an HTTPAdapter; retry count/delay/timeout from config.


### Cache qualification (checked 2026-11-01)

The [Anthropic prompt-caching documentation](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) permits four explicit breakpoints and a 20-block lookback. Claude Sonnet 4.6 requires at least 1,024 cacheable tokens; 5-minute writes cost 1.25 times ordinary input, 1-hour writes twice ordinary input, and reads 0.1 times ordinary input. The existing client TTL and compatibility-header handling are preserved.

The [OpenAI caching guide](https://developers.openai.com/api/docs/guides/prompt-caching), [Chat Completions request reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create), and [GPT-5.6 model page](https://developers.openai.com/api/docs/models/gpt-5.6) describe explicit `prompt_cache_breakpoint` content fields and `prompt_cache_options` for GPT-5.6 and later. Their minimum is 1,024 tokens, with up to four writes; Chat Completions documents a 30-minute TTL. The existing client capability layer does not advertise these fields, so this change retains automatic caching rather than widening the provider contract or changing models, mode or TTL. A stable payload or a mocked HTTP request proves placement only: a real hit requires provider-reported cache-read usage. A miss must preserve identical instructions and ordinary completion behavior.

## Error taxonomy

| HTTP outcome | Exception | Notes |
| --- | --- | --- |
| 401 | `ChatAuthenticationError` | |
| 429 | `ChatRateLimitError` | Carries the provider `Retry-After` when present |
| other 4xx | `ChatBadRequestError` | Real status preserved (402/403 credit-terminal distinction) |
| 5xx | `ChatProviderError` | |
| 2xx the reply parser refuses | `ChatUnreadableReplyError` | No status; terminal in `Agents/model_retry` (TASK-34100.5.2) |
| transport failure | `ChatProviderError(504)` | `RequestException` mapping |
| already-typed Chat errors | re-raised | Redacted when the request is sensitive |
| ValueError/TypeError/KeyError | `ChatBadRequestError` | "Configuration/Parameter Error" |

Retry layers: transport retries inside handlers (idempotent POST, 429/5xx) → semantic retry honoring `Retry-After` in `Agents/model_retry` → cross-provider fallback chain (ADR-110, credit-terminal detection) at the agent layer.

DeepSeek response-validator failures are terminal `ChatProviderError(status_code=None)`
in both body and streaming paths. The Console preserves that classification and
the host-owned validation reason; it must not turn a rejected HTTP-200 body into
a retryable 502. Response values and tool arguments are not included in errors.
OpenRouter, Groq, Mistral, Moonshot and Z.ai raise the shared
`ChatUnreadableReplyError` (a `ChatProviderError` that cannot carry a status)
for a body or stream their hosted parser refuses, through
`hosted_chat.unreadable_reply_error`; they used to raise a retryable 502. That
covers a 200 body that arrived whole but is not a JSON object (`owned_json_post`'s
`refused_body_protocol_error`, which only these five pass), including a whole
body `requests` cannot decode (behind a BOM, or under a wrong charset label)
and one nested deeper than the hosted parser accepts; an event the
parser rejects, bytes the SSE decoder rejects, and a `[DONE]` sent before the
finish metadata. It keeps its class across `project_provider_error` and the
sensitive re-raise in `chat_api_call`, and Console words it "the app could not
read the reply" (TASK-34100.5.2). It is never retried in place, but a
configured fallback chain (ADR-110, or a preset's ADR-200 targets) is still
consulted, as it was for dev's 502. A reply that was cut off is not one: a
stream whose bytes stop arriving, or whose body ends before its terminal
record (a server or proxy closing it early, even after content); a body whose
read fails; an empty body; a body whose wire bytes (urllib3's `tell()`) fall
short of its `Content-Length`, checked here because urllib3 1.26 returns such
a body without an error; and a body with neither `Content-Length` nor
chunked framing that stops partway through its JSON, which `requests` reads
without an error because the close is what ends it. That judgement
(`hosted_chat._body_was_cut_short`) decodes the bytes by their own encoding
and is linear in the body, because it runs on the send path, holding the GIL,
on every retry. The engine marks the stream case
`HostedChatProtocolError.cut_off` and the wrappers leave it raw, and
`owned_json_post` raises the body cases as its own transport 502, so each
stays a retried 502. DeepSeek's validator error above (TASK-34100.5.2.4) and
the engine presets' "malformed successful response" 502 (TASK-34100.5.2.3)
are unchanged.
DeepSeek `length`/`content_filter` turns may have no final text; their finish state
and usage survive normalization. They cannot carry executable tool calls, and an
empty turn does not itself complete or seal an agent review (TASK-40127).
Whole-response DeepSeek tool calls may also include `index`. The adapter opts
into the existing named-tool-metadata allowance through `hosted_chat_request`;
normalization drops that field while retaining validated IDs, order, function
arguments and usage. Other providers retain the default strict tool shape.

## model_capabilities

`ModelCapabilities` resolves per-model facts from `[model_capabilities]`: direct `models` mappings > per-provider `patterns` regex > models.dev gap-fill (opt-in, network-free) > defaults. Explicit model/pattern rows retain precedence. When no explicit row matches an Anthropic Claude4+ family, its vision capability is overlaid on the models.dev result while preserving other metadata, such as the context window; without a catalog row the family rule supplies vision alone. Consumers: vision gating for attachments (`Chat/attachment_core`), context-window-based truncation (`Utils/token_counter`), per-provider tools payload builders, and thinking configuration (Anthropic enabled/disabled/adaptive budgets vs effort-style shapes; thinking budgets auto-grow `max_tokens` when needed; per-family predicates for moonshot/zai/deepseek too).

The exact Haiku 5.5 family rejects `temperature`, `top_p`, `top_k` and fixed
`thinking.budget_tokens`, per its [migration guide](https://platform.claude.com/docs/en/models/haiku-5-5/migration-guide).
The shared Anthropic predicates omit sampling and reuse the existing adaptive
thinking/effort mapping; Haiku 4.5 keeps its sampling and fixed-budget behavior.
This is a documented capability correction, separate from the August 2026 live
probes for older families.

## Model catalog auto-refresh (ADR-020)

Providers refreshed: OpenAI, Anthropic, MistralAI, Moonshot, OpenRouter, QwenCloud, ZAI (`AUTO_REFRESH_PROVIDER_LIST_KEYS` — the code is authoritative; QwenCloud postdates the ADR prose).

- **Disk cache**: `model_catalog_cache.json` in the user data dir — IDs + timestamps only; bounded (2 MiB, 128 entries, 100 models/entry).
- **Consent-gated**: first startup shows a consent modal; allow persists consent, deny also disables auto-refresh. Refresh runs as an exclusive worker (`model-catalog-refresh` group).
- **Flow**: per provider — skip if disabled → resolve key (OpenRouter's catalog is public) → skip if disk entry fresh → discover models (`GET <base>/models`, metadata scrubbed) → compute new ids → append-only write-through to config **only** for opted-in providers and never on an oversized first fetch (that sets a baseline and appends nothing) → record to the disk cache atomically → prune cache to configured providers.
- **Selector merge**: capped at 50 merged entries; saved ids first, then discovered-only; for auto-refreshed cloud providers an endpoint-scoped snapshot is authoritative for new selector choices (retired ids drop out), while the active session model is preserved. One consolidated notification is forwarded down the screen stack (Textual messages only bubble up).

Config (`[model_catalog]`): `auto_refresh_enabled` (default true), `refresh_consent_recorded`, `stale_after_hours` (24), `auto_refresh_disabled` (provider list), `write_to_config` (providers), `use_models_dev` (default false).

## Local backends and managed servers

Local handlers read the immutable `[api_settings]` runtime snapshot. Managed server starts live in `Event_Handlers/LLM_Management_Events/`: per-backend command builders (`--model/-m --host --port` for llamacpp/llamafile), a claim-based lifecycle (`reserve_server_launch`, `run_server_subprocess`, bounded terminate) keyed to app-held `Popen` handles, and the Lab/Models UI for start/stop. Transformers/ONNX participate via local summarization/embedding paths rather than the chat handlers.

For llama.cpp, `LLM_Management/llamacpp_connection.py::local_launch_target` derives the canonical readiness root from the same arguments and frozen child environment admitted by Start. It recognizes TLS key/certificate pairs and API prefixes; incomplete, repeated, option-value-ambiguous or noncanonical transport evidence yields no automatic target. The exact claim retains the target and the setup view reuses it on launch/remount, without rebuilding an HTTP root. A missing target leaves a bounded recovery state and permits explicit existing-endpoint verification with `external_server` authority. Process Stop authority remains in the lifecycle claim. HTTP probes retain normal certificate validation, no redirects, exact-endpoint credentials, and request-generation/liveness fences. ADR-119's snapshot envelope still excludes TLS/custom prefixes. See [Lab transport checks](../User_Guide/lab.md#llamacpp-transport-checks).

`llamacpp_observations.py` reads model-specific `/props` and optional `/metrics` after an explicit Lab refresh. GETs use the verified prefix and model with `autoload=false`. Legacy properties without an alias require `/v1/models` to confirm a sole exact model. One worker has a four-second aggregate deadline and caps each body at 64 KiB. Publication requires the same current target, credential and mounted panel. The Lab keeps the latest UTC timestamp and allowlisted numbers in the view. Console and Lab share the `/props` per-slot parser. The Lab gets the requested size from captured Start inputs and the observed total from the owned child's bounded startup evidence. The rate gauges belong to the server's scrape window, and cache gauges describe occupancy. [Lab runtime observations](../User_Guide/lab.md#view-runtime-observations) · [ADR-114](../../backlog/decisions/114-llamacpp-lab-console-connection-authority.md) · [ADR-052](../../backlog/decisions/052-console-conversation-memory-and-compaction-policy.md)

**Launch fit** binds a session-only request to checked option syntax from the
selected runtime generation. Preview and Start share the same validator.
The worker rechecks the runtime, device, and admitted GGUF before one spawn.
The Lab reads bounded startup and serving facts from the same process pin,
and displays them alongside the frozen Start inputs. Snapshot readiness and
operations require the owned listener and complete state-affecting runtime
evidence. [ADR-390](../../backlog/decisions/390-llamacpp-launch-fit-and-profile-comparison.md) · [Lab launch fit](../User_Guide/lab.md#fit-the-next-llamacpp-launch)

The llama.cpp Lab stores custom runtime selections in a revisioned private registry. Start pins the selected registration and revalidates its locator, file identity and contents before spawning. Registered launches write their runtime and managed model claims before spawn so deletion and replacement can honor them after an app restart. The snapshot sidecar records the exact registered generation for Save and Restore. [ADR-411](../../backlog/decisions/411-llamacpp-runtime-ownership.md)

The Lab’s GGUF details use `Model_Artifacts/gguf_admission.py` to read the bounded local header. An external read uses its selected regular-file descriptor. A managed read resolves the single declared GGUF under its exact ready artifact lease. The view holds one source-bound observation in memory and rechecks file identity while it is visible. Training context and file-local tensor elements are structural evidence. Serving observations and memory estimates keep their own inputs. [Lab model details](../User_Guide/lab.md#read-the-selected-ggufs-model-details) · [Artifact ownership](../../backlog/decisions/025-shared-stt-artifacts-and-runtime-routing.md)

The **Projector** picker binds one explicit companion to the current GGUF source. Managed choices come from purpose-tagged dependency manifests. External choices carry an in-memory file stamp. Preview and Start share option conflict validation. The worker hashes the exact projector, checks the launch file again before spawn and transfers one lease set and durable artifact marker to the exact process claim. The marker covers the managed model closure and projector, including launches from a manual binary. Snapshot admission uses the captured projector digest in the existing sidecar schema and rechecks the file during readiness, Save and Restore. [Lab projector selection](../User_Guide/lab.md#choose-a-projector-for-a-gguf) · [ADR-408](../../backlog/decisions/408-llamacpp-model-associations-and-projector-authority.md) · [ADR-119](../../backlog/decisions/119-llamacpp-prompt-cache-snapshot-ownership.md)

`llamacpp_associations.py` owns a private revisioned map from exact managed GGUF refs to profile IDs and optional registered runtime generations. Runtime defaults and an independent runtime choice each use a null reference. Recall resolves current owner evidence before the Lab updates tuning and uses runtime registry CAS for a changed next-Start selection. The mounted draft fences publication on source change or departure. Backup discovery and external restore treat this directory as device-local. [ADR-408](../../backlog/decisions/408-llamacpp-model-associations-and-projector-authority.md) · [Lab saved setups](../User_Guide/lab.md#remember-a-setup-for-a-managed-gguf)

`llamacpp_runtime_install.py` acquires a reviewed release using a credential-free GitHub transfer with a restricted redirect policy. The installer verifies its archive digest and complete layout, then writes a private per-generation manifest and publishes the sealed directory with a no-replace rename before committing the registry. An independent installer lock serializes transfers. The registry lock covers publication and the revision commit. Recovery reconciles the operation marker against the current registry, previous revision and process claims. An installed runtime uses the absolute executable and working directory from that manifest, and its Start claim validates every reviewed payload file before spawn.

Runtime qualification captures the registered launch and GGUF file identities before spawn. The explicit Lab action ties a bounded completion from the reserved alias to the live child's listener, model digest, observed CPU tuning and build. The receipt is published within the current connection and process authority. The registry retains two distinct good generations per model and settings. Rollback revalidates the target and changes the next selection. Owned removal first retires launch authority in both recoverable revisions, then removes only the stamped bundle members. An interrupted deletion retains a tombstone for reconciliation. [ADR-411](../../backlog/decisions/411-llamacpp-runtime-ownership.md)

The native gate qualified b13144 and b13145 for the same GGUF and CPU settings on macOS 26.5.2 (25F84) arm64. The mounted Lab exercised both kinds of rollback, exact Stop after monitor failure, Console adoption and removal. [Native release gate](../superpowers/reviews/2026-12-11-llamacpp-native-release-gate.md)

`llamacpp_profile_comparison.py` runs fixed, single-slot SSE requests against
purpose-scoped children from `Event_Handlers/LLM_Management_Events/llamacpp_comparison_owner.py`. Runtime qualification lives alongside the launch lifecycle in that package. Projector selection and identity checks live in `LLM_Management/llamacpp_projector_sources.py` so snapshot admission and launch preview share the same domain checks. The Lab captures
exact model and checked runtime refs and two immutable tuning arms at
confirmation. The run holds a per-profile exclusive lock and run-wide
artifact and runtime leases. Each fresh child receives separate process pins,
numeric loopback listener attestation and a new credential. Serving owners
hold the shared side of the interlock on the reviewed platform. Retained
process evidence fences starts until exit is proven. The comparison validates
per-request counts, first-token timing, cache reuse and effective tuning before
publishing a result. The comparison claim stays outside serving readiness,
Console adoption, qualification and snapshot ownership.

`llamacpp_comparison_store.py` writes a revisioned catalog of at most 20
complete results inside the private profile root. The publication boundary
serializes the atomic replacement with cancellation while the run leases
are held. Private roots also exclude the catalog from portable backup and
recovery destinations. [ADR-390](../../backlog/decisions/390-llamacpp-launch-fit-and-profile-comparison.md) · [Lab comparison workflow](../User_Guide/lab.md#compare-two-llamacpp-launch-profiles)

An explicit executable check caches a bounded build token and option names against the registered generation. Only complete help can establish that a structured tuning flag is absent. Preview and Start use the same argument builder, including observed aliases and the advertised Flash Attention form. The Lab observes file stamps off the UI thread and drops stale evidence. Device choices come from a bounded check in the mounted Lab and reach the server argv only after Start confirms the chosen selector on the exact lease. The server claim freezes the redacted launch summary. [ADR-165](../../backlog/decisions/165-llamacpp-tuning-profiles-and-startup-diagnostics.md)

The shared local OpenAI-compatible sender fixes SSE decoding to UTF-8 before
iterating response lines, including when the response omits or misstates its
charset. Requests otherwise defaults charset-less `text/event-stream` to
Latin-1 and corrupts literal Unicode before JSON parsing. Console llama.cpp
requests with native tools use this shared sender; tool-free llama.cpp requests
use the separate HTTPX gateway path. `Tests/LLM_Calls/test_local_sse_encoding.py`
exercises real Requests response construction and byte decoding with fragmented
Unicode, escaped JSON, ASCII, normal exhaustion and consumer Stop. This corrects
new streamed replies; it does not reconstruct previously corrupted messages.

### External Strata and PolyStrata servers

`strata` and `polystrata` are separate canonical local providers, with independent
`api_settings` and saved model lists. They reuse `chat_with_llama(provider_name=...)`
and the shared compatible HTTP adapter, while staying out of the llama.cpp-only
direct Console path and server-management assumptions. Their optional credential
source is resolved through the existing provider credential contract; a resolved
keyless Console selection is never replaced by a stored key in the adapter.

Discovery uses `/v1/models`, including `meta.n_ctx` for the selected model's context
window. An optional bounded background `/props?model=...&autoload=false` probe
reads tool capability without requesting a model load. Missing properties leave
capabilities unknown. Native tools require both `supports_tools` and
`supports_tool_calls`; a template string alone grants nothing. Existing explicit
per-model settings and exact template replay policies still apply.

Their reasoning controls use top-level `reasoning_effort` (`none`, `low`, `medium`,
`high`) and `reasoning_budget_tokens`. The shared local stream adapter forwards
SSE `data:` lines and turns control lines into empty iteration checkpoints, which
Console ignores. Comments and `event`/`id`/`retry` fields never enter prose, and
keep-alive traffic returns control so Stop can settle the stream on its owner. This also fixes the llama.cpp path used when native tools select that
adapter. Legitimate assistant text containing "heartbeat" is unchanged.

The upstream contracts and client-only qualification scope are recorded in
[Settings](../User_Guide/settings.md#strata-and-polystrata) and
`Tests/Chat/test_strata_providers.py`.

## Boundaries

- `LLM_Calls/*` — transport + payload assembly per provider; knows config sections, never UI.
- `Chat/Chat_Functions.py` — dispatch, param projection, error mapping, usage recording. `Provider_Contract/` — the shared exception contract and provider types that Chat, Agents and LLM_Calls all import.
- `LLM_Provider_Catalog/` — model **list** discovery only; never builds chat requests.
- `model_capabilities.py` — per-model request-shape facts consumed by handlers and UI.
- Console layers (`console_provider_gateway`) consume dicts/SSE from handlers and must not reimplement dispatch.

## Verified gotchas

1. `MCP/tools.py::chat_with_provider` is a deliberate `NotImplementedError` stub referencing a removed upstream API — the real seam is `chat_api_call`.
2. Handlers return heterogeneous shapes (str | dict | SSE generator); `chat_api_call` must not normalize them.
3. Only OpenAI Responses stream events are translated to chat SSE; other providers' streams pass through in their own shape.
4. The `provider_name` parameter exists only for local handlers (`PROVIDERS_WITH_PROVIDER_NAME`).
5. Endpoint labels in logs/metrics are redacted and cardinality-bounded — never log raw endpoint strings with credentials.
6. Every handler checks the base URL it is about to use, pinned or from its own table, with `Provider_Contract/provider_endpoint_contract.endpoint_refusal` before any request: the local and custom adapters and the engine (TASK-41131), and the first-party cloud adapters (TASK-41522; the strict ones through `hosted_chat.owned_json_post`). A refusal is a status-less `ChatConfigurationError` naming the adapter and the contract's reason ("Groq API URL: …"; the engine says "API base URL"). Moonshot, Z.ai and QwenCloud normalise their base first, so they still refuse a malformed one (query, fragment, user info, zone id) with their own copy; QwenCloud's check reads the normalised base, so a pasted `/v1/responses` endpoint keeps working, and Console reads it the same way (TASK-41722). A gateway base is accepted (see [Base-URL overrides and the endpoint contract](#base-url-overrides-and-the-endpoint-contract)).

## Related docs

- [chat-pipeline.md](./chat-pipeline.md), [console.md](./console.md) — the streaming consumers
- [rag.md](./rag.md) — embeddings share the provider config surface
- `backlog/decisions/020-automatic-model-catalog-refresh.md` (amends ADR-002)

## Native continuation identity

Provider engines produce canonical execution state; `console_agent_bridge` binds it to the exact raw selected provider before runtime custody. Continuation JSON V3 retains both identities and composes a nullable managed envelope in the existing private message column. The managed MAC covers the raw pin; legacy V1/V2 serialization and V2 signature input are unchanged. Host history/recovery validates execution provider, protocol, model, full normalized base and exact selection. Engine replay validates only canonical execution identity, after the host check. No display-origin inference or registry lookup can recreate missing durable selection authority.

The custom-hosted entry in `Chat_Functions.CUSTOM_PROVIDER_PARAM_MAP` forwards the existing `provider_continuations` argument, so a second native request includes the saved assistant call and completed result. This is the sole additional forwarding key relative to legacy custom endpoint maps. Moonshot, ZAI and the hosted engine retain their existing wire protocols. Private reasoning stays in the continuation/trace sidecar and is not projected into ordinary assistant text by the recovery translator. Session-only destinations remain ephemeral; their full bases are excluded from durable dispatch identity (ADRs 063, 147, 179).

Durable continuation is optional for a send. `resolve_console_destination` pins the continuation tuple (execution provider, protocol, full base) only when the dispatch checkpoint can record it; an unconfigured engine preset pins its record default, the URL the engine itself sends to. A blank, credentialed, query/fragment-bearing or oversized base leaves the tuple empty: the send proceeds and is not resumable. No default setup loses resume this way: only moonshot, zai, deepseek and engine presets produce continuations (legacy `chat_with_<provider>` handlers have none), every one of them that is ready under the shipped config resolves a durable tuple (pinned by `test_shipped_default_continuation_destinations_stay_durable`), the four workspace-URL presets block until a base is configured, and a credentialed or query/fragment base could never hold a continuation even before, because the checkpoint parser rejects it. The one deliberate loss is a tuple too large for the 2,048-byte dispatch checkpoint (each identity may otherwise reach 4 KiB): it stays non-durable for safety. `console_continuation_binding.continuation_can_be_durable` runs the native tool loop with ephemeral continuation durability for temporary sessions, session-only endpoints and dispatches whose checkpoint has no tuple (including pre-upgrade checkpoints, which dispatch recovery accepts on identity alone). A spawned sub-agent's native rounds are always ephemeral, set by `AgentService._run_one`, since no assistant row owns them (TASK-41651). A dispatch checkpoint constrains only the assistant message it owns: a regenerate, retry, continue or edit run that starts while another message owns dispatch recovery keeps its durable continuation (bound by its own host target), as on dev.

## Custom hosted streamed usage

`CUSTOM_HOSTED` requests `stream_options.include_usage` on streaming requests
through the existing preset flag (ADR-179); non-streaming payloads are unchanged.
The hosted parser still accepts a custom stream that omits usage. Console's
call-scoped usage tap reads top-level usage first, including its explicit
null/malformed presence, and otherwise accepts usage from one terminal choice
without rewriting the event. Automatic work still requires complete nonnegative
integer usage: missing or malformed counts retain the reservation and pause the
chain with `usage_unknown` (ADR-134). There is no estimate/refund fallback.

A custom endpoint that rejects the option is not a send failure:
`hosted_chat.owned_json_post` retries once without `stream_options` when a 400
(or FastAPI-style 422) body names it, as `chat_with_openai`/`chat_with_huggingface`
do. The engine enables this only for records whose stream may end without usage
(`tolerant_response_extras` or `stream_usage_optional`); a strict preset keeps the
clean 400, because a usage-free retry would bill a whole generation and then fail
for missing usage. Any other rejection (or a second one) surfaces as the ordinary
typed provider error, and the degraded stream simply carries no usage (so
automatic work pauses with `usage_unknown` rather than estimating).
The local synthetic two-request differential for TASK-35582 established that the
qualification server omitted usage without the option and supplied complete
usage with it. This diagnoses the current server behavior; the earlier retained
HTTP-status-only packets cannot establish their exact raw response fields.
The 2026-11-01 integrated qualification records deterministic adapter/loopback-responder inputs, not cloud model behavior or cache savings. The checked launch environment contains no OpenAI, Anthropic or OpenRouter API key variables; user config/keychain credentials were outside the isolated launch scope. No live provider cache-read/write counters were obtained, and cache switches, TTLs and provider capability gates were not changed.
