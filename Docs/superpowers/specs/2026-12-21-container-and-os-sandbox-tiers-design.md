# Design Spec: Workspace-Bound Docker/Podman and Native OS Sandbox Execution Tiers (`TASK-48306`)

- **Date:** 2026-12-21
- **Task:** `TASK-48306`
- **ADR:** `backlog/decisions/426-dual-posture-shell-and-cross-platform-sandboxing.md`
- **ADR required:** yes (`backlog/decisions/426-dual-posture-shell-and-cross-platform-sandboxing.md`)

## Architecture

- **`tldw_chatbook/Tools/sandbox_executor.py`**:
  1. **Container Tier (`docker` / `podman`):** `build_container_run_argv` constructs hardened invocations with `--rm`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`, `--cpus`, `--memory`, `--pids-limit`, `--tmpfs=/tmp`, default `--network=none` (plus optional egress proxy env vars), explicit admitted-root bind mounts (`:ro` or `:rw`), and tmpfs masking over per-binding `excluded_relpaths`.
  2. **Native OS Sandbox Tiers:**
     - **macOS (`seatbelt`):** generates a deny-default-write Seatbelt profile confining writes to admitted writable roots + scratch, masking exclusions from both read and write, and denying network when `network_mode == "none"`.
     - **Linux (`bwrap`):** builds `--unshare-all` / `--die-with-parent` invocations binding only admitted roots and masking exclusions with tmpfs overlays.
     - **Windows (`windows_restricted`):** enforces `JobResourceLimits` via `Utils/process_tree.py::spawn_contained_subprocess` and fails closed if `windows_job_object_available()` is `False`.
  3. **Fail-Closed Preflight & Badge Truthfulness:** `preflight_sandbox()` verifies backend availability before launch; `SandboxExecutor` raises `SandboxUnavailableError` on preflight failure (never silently falling back to host) and computes truthful UI badges + `allows_auto_approval()` gating.
  4. **ADR-281 Review Boundary (`reserve_review_boundary`):** enforces `max_bytes` and `max_files` before materializing any bytes, rejects path traversal, creates a private `0700` disposable directory under `parent`, and returns a `ReviewBoundaryLease` with verified `release()`.
