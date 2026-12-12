# llama.cpp Lab runtime capability verification

December 11, 2026. [TASK-32729](../../../backlog/tasks/task-32729%20-%20Add-runtime-aware-llama.cpp-device-controls-and-advanced-help.md) follows [ADR-378](../../../backlog/decisions/378-llamacpp-runtime-ownership.md) for runtime evidence and [ADR-165](../../../backlog/decisions/165-llamacpp-tuning-profiles-and-startup-diagnostics.md) for tuning.

| Acceptance area | Evidence |
| --- | --- |
| Exact runtime help | Mounted tests searched observed option names and Chatbook descriptions with the keyboard, switched runtimes during an in-flight check, and cleared help after replacing the file. Legacy flag evidence required a new check. |
| Tuning compatibility | An older fixture advertised `-c`. Preview and Start emitted that alias for context, rejected a tuning flag absent from complete help before spawn, and preserved the saved profile. Tests covered both forms of Flash Attention and the explicit expert path for unknown flags. |
| Device admission | A mounted Start passed the chosen selector to the registered child. The worker rechecked the same leased executable, refused a disappeared selector, and rejected conflicting expert and environment overrides. Real helper tests held the runtime and managed GGUF pins through process exit. |
| Session and launch isolation | A restart required another device check. Changing the device for the next launch preserved the current process, preview and claim. Retained regression tests exercised the existing verified target and Console handoff. |
| Bounded output | Subprocess fixtures covered capped stdout and stderr, malformed and partial help, unrelated or ambiguous device rows, deadline and cancellation. The registry stored the build and normalized flag evidence. Device names, paths from probe output, physical IDs and free-memory text did not appear in it. |

## Test runs

- 389 backend tests passed across runtime registration, probes, profiles, preview, launch, GGUF source ownership and snapshots.
- 13 mounted Lab regressions passed, including the normal Start and Stop path with an explicit device.
- 8 design-token governance tests passed. Ruff and whitespace checks passed.
- The isolated Homebrew `llama-server` check passed on macOS arm64. Build `b11146 (7fe450e19)` returned 256 projected options marked partial and an admissible device list. The concurrent test run hit the native check deadline. The isolated retry completed with the original deadline.

The first, broader UI run reported two runtime-check timeouts on the earlier
implementation. The final runtime and preview run passed both cases after
the read-only observer stopped competing for the probe's registry lock.
Ten GGUF source UI tests failed before mounting with
`raw_source_selection_changed`. The same ten tests reproduced that profile
setup failure on the exact predecessor and the final implementation.

The native check ran executable metadata commands. Model inference and release-matrix qualification remain separate acceptance work.
