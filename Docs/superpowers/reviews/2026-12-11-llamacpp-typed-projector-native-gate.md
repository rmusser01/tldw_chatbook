# llama.cpp typed projector native gate

December 11, 2026 · TASK-32737. [ADR-385](../../../backlog/decisions/385-llamacpp-model-associations-and-projector-authority.md) · [ADR-119](../../../backlog/decisions/119-llamacpp-prompt-cache-snapshot-ownership.md)

The mounted Lab passed the image inference and snapshot restart gate on
macOS 26.5.2 (25F84), Apple Silicon arm64. The final opted-in run passed in
49.66 seconds with zero skips and reproduced the earlier run's token counts.

## Reviewed inputs

| Input | Exact identity |
| --- | --- |
| Runtime | b13144, commit `279ba5e94eafd82b0ef120dcfae8ba09af4ddc12` |
| Release archive SHA-256 | `cdffe6713525ebcd57fa46b0f4cc52d69c9d50a511f4d3dde9d8cd68945e6ced` |
| Installed bundle fingerprint | `f77e1f80e91d8d6935f21a3473a582040312ea6ab67f68bc508b67948d4dddd0` |
| Executable SHA-256 | `4f93ed7028b726f0df2db407d81621d939c7afff92625abd48ae1bba8f74bed6` |
| SmolVLM-500M Instruct Q8 model SHA-256 | `9d4612de6a42214499e301494a3ecc2be0abdd9de44e663bda63f1152fad1bf4` |
| SmolVLM-500M Instruct Q8 projector SHA-256 | `d1eb8b6b23979205fdf63703ed10f788131a3f812c7b1f72e0119d5d81295150` |
| Synthetic image A SHA-256 | `65aa541ed5aeb6f303383d6f029b34894c4cd43b32c0a8dcbb07f52f22173aef` |
| Synthetic image B SHA-256 | `e1d59b898925617153954d8f33f989d9d54bc43218e2bc4fce4d5fef7d9f80fe` |

The model and projector came from the same immutable upstream revision
`72e986006ef53e37cdd3f6d4241c90b0f01df376`. The release installer validated the
whole archive and published the reviewed managed bundle. The verifier
supplied a local archive at the transport boundary. [Official b13144 release](https://github.com/ggml-org/llama.cpp/releases/tag/b13144) · [Pinned model](https://huggingface.co/ggml-org/SmolVLM-500M-Instruct-GGUF/blob/72e986006ef53e37cdd3f6d4241c90b0f01df376/SmolVLM-500M-Instruct-Q8_0.gguf) · [Pinned projector](https://huggingface.co/ggml-org/SmolVLM-500M-Instruct-GGUF/blob/72e986006ef53e37cdd3f6d4241c90b0f01df376/mmproj-SmolVLM-500M-Instruct-Q8_0.gguf)

The test used a disposable profile and artifact store. It imported the
projector through the Lab and selected its managed reference from the picker
with the keyboard. Each Start used the same exact model and projector with
one slot, 4,096 context tokens, two generation and batch threads, batch and
microbatch sizes of 256, f16 KV cache and Flash Attention off. Explicit
arguments selected CPU for both parts (`--device none --n-gpu-layers 0
--mmproj-device none --no-mmproj-offload`). Fit, warmup and the RAM prompt
cache were off. The canonical JSON of the captured compatibility settings
had SHA-256 `fcd574515c7b33d1094428aa7730a561fcf10724259692d0e014343c3476568a`.

## Observed reuse

| Request | Reused tokens (`cache_n`) | Newly processed (`prompt_n`) | Total |
| --- | ---: | ---: | ---: |
| Cold image A | 0 | 147 | 147 |
| Native image A → B | 10 | 137 | 147 |
| Restored image A → A | 146 | 1 | 147 |
| Independently restored image A → B | 10 | 137 | 147 |

Each image request produced a nonempty completion through `chatbook-llamacpp`
with the same prompt, temperature 0, seed 1 and eight-token limit. The Lab
verified the current owned listener and alias before inference. It refused
deletion of both managed artifacts while the first child held them.

A second clean child populated and saved image A through the snapshot UI.
The v2 sidecar recorded build `b13144-279ba5e94`, the exact registered bundle
generation, the two GGUF digests and 154 saved tokens in 6,311,464 bytes. The
Lab restored that snapshot before sending image A and image B in independently
started children. Each child used a fresh numeric loopback port and was stopped
and reaped. The runtime and artifact claim directories were clear at the end.

The result qualifies this image configuration on the measured host. A mounted
Lab regression with distinct typed projector digests showed **Different
configuration** and disabled **Restore** before a POST while keeping the saved
record available. The earlier raw-argument smoke remains a separate opt-in
case. [Gate command and local fixture inputs](../plans/2026-12-11-llamacpp-model-associations.md#required-native-image-gate)
