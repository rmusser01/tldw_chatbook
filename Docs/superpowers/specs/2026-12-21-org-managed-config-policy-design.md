# Design Spec: Layered Org-Managed Configuration & Signed `tldw_server` Policy Bootstrap (`TASK-48313`)

- **Date:** 2026-12-21
- **Task:** `TASK-48313`
- **ADR:** `backlog/decisions/428-multi-instance-headless-cli-and-antigravity-interop.md`
- **ADR required:** yes (`backlog/decisions/428-multi-instance-headless-cli-and-antigravity-interop.md`)

## Architecture

- **`tldw_chatbook/Utils/managed_policy.py`** (kernel layer, stdlib + `tomllib` only):
  1. **OS-standard managed policy paths:** `/etc/tldw_cli/managed.toml` (Linux/macOS) and `%ProgramData%\tldw_cli\managed.toml` (Windows).
  2. **Permission validation:** refuses symlinks and POSIX world-writable (`mode & 0o002`) policy files with `ManagedPolicySecurityError`.
  3. **6-layer precedence:** `CLI flags -> env vars -> Org Managed Locked Keys -> user config.toml -> Org Managed Defaults -> built-in defaults`.
  4. **Locked-key enforcement & Settings attribution:** `LayeredConfigResolution` tracks every locked dotted key path, returns `"Managed by organization"` (or `"Managed by <org>"`) attribution for Settings UI read-only rendering, and rejects mutations via `reject_locked_user_edit`.
  5. **Signed `tldw_server` policy snapshot cache:** verifies HMAC-SHA256 signatures in constant time and caches verified snapshots locally for offline continuity, failing closed on tampering.
