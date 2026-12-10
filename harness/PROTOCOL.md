# Current-dev first-send diagnostic

This one-shot run measures one instrumented first send at 9fc2b5ae on GitHub
Actions macOS 26. The local HTTP/SSE fixture, exact rendered-input and reply
checks, original readiness, config, ordered schema and trace, bounded
observer, strict logs, normal shutdown and native ownership checks are
preserved. The frozen complete config reference was independently reproduced
in two key-free controls before launch, including the onboarding writer.

The experiment uses existing ADR-230 (Console Send) and ADR-126 (storage and
retirement). It changes no product source. Interpret only qualified samples.
Overlapping inclusive times cannot be added. Any candidate needs a separate
frozen, unprofiled eight-send comparison and the protected release gate.
