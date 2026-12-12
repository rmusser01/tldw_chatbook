# ADR-385 — llama.cpp model associations and projector authority

**Status** Accepted for implementation planning

Date: 2026-12-11

**Scope** The llama.cpp Lab’s remembered setups and explicit projector selections. [TASK-32735](../tasks/task-32735%20-%20Define-llama.cpp-model-profile-and-projector-association-ownership.md) · [Design](../../Docs/superpowers/specs/2026-12-11-llamacpp-model-associations-design.md) · [Implementation plan](../../Docs/superpowers/plans/2026-12-11-llamacpp-model-associations.md)

**Allocation** The draft used 384. Research Studio held that number in a concurrent worktree, so this decision moved to 385 before publication.

## Decision

1. The Lab can remember one setup per exact managed model `ArtifactRef`, including the immutable revision, variant and shard-group identity. A setup references a saved tuning profile and optionally an exact registered runtime generation. A profile reference follows edits to that profile’s stable ID. **Runtime defaults** clears structured tuning, and **Keep current runtime** leaves executable selection with the Lab’s runtime controls. A new revision or different shard group starts with its own empty association lookup. External model files have session-local selection only. [Model artifacts](025-shared-stt-artifacts-and-runtime-routing.md) · [Tuning profiles](165-llamacpp-tuning-profiles-and-startup-diagnostics.md) · [Runtime registration](378-llamacpp-runtime-ownership.md)
2. The association document belongs to the active profile’s private, device-local data. It has a strict versioned shape, a 128-row limit, a 256 KiB document limit and compare-and-swap writes. Names and tuning remain with the profile repository. Executable locators and qualification histories remain with the runtime registry. The association store excludes local paths, projectors, expert arguments, endpoints, credentials and Console sampling. Portable backup and profile sync exclude the association store.
3. **Remember setup**, **Recall setup** and **Forget setup** require explicit actions. Recall applies current saved tuning and the exact runtime to the next launch using the existing next-Start selection. It never starts a server. Missing or changed references make the row unresolved and preserve the current draft. Replace an unresolved row using a deliberate new Remember action or remove it with Forget. A saved row neither owns nor pins its resources. Resource deletion and runtime rollback keep their existing authorities.
4. A projector is an explicit companion of the current model selection. A managed projector is an immutable, purpose-tagged GGUF dependency with its own exact reference and verified payload digest. An external projector is a session-local selection of one file. Both can be cleared without deleting any files. A reviewed bundle declaration or verified same-repository immutable revision can suggest an already installed companion. The user confirms every pair. Names and bounded modality hints offer guidance only. [Local GGUF admission](025-shared-stt-artifacts-and-runtime-routing.md) · [llama.cpp projector documentation](https://github.com/ggml-org/llama.cpp/blob/b13144/tools/mtmd/README.md#how-it-works-and-what-is-mmproj)
5. Before spawn, the worker acquires the ordered union of the exact managed model closure and managed projector lease. The same process owner holds the lease set and one durable artifact pin until its child and process group are gone. The artifact pin also applies when a manual executable uses the typed managed projector path. A definite pre-spawn failure unwinds acquired resources. An ambiguous spawn, failed stop or surviving descendant retains them. Closed views and stale callbacks have no release authority. [Process and connection authority](114-llamacpp-lab-console-connection-authority.md) · [Runtime process ownership](378-llamacpp-runtime-ownership.md)
6. Preview and Start share launcher validation for the typed projector and its equivalent expert inputs. A conflict stops Start before spawn. Unset preserves the existing expert path. Snapshot Save and Restore compare the actual projector content digest, exact runtime and model identity, and effective state under the existing transport envelope. An unknown or changed projector blocks those actions while the old record stays available for inspection. An image qualification requires actual inference and measured same-image and changed-image controls after restart and restore. [Snapshot ownership](119-llamacpp-prompt-cache-snapshot-ownership.md)

## Alternatives considered

| Approach | Trade-off |
| --- | --- |
| Put paths and a full command in each profile | Easy to recall as one record. It would give reusable tuning ownership of file locations, credentials and runtime-specific inputs. |
| Automatically apply model defaults or rank companions by filename | Saves a deliberate action. A model change could overwrite an edited draft or select an unrelated projector with a similar name. |
| Add projector selection to the model’s immutable manifest or remembered setup | Convenient for repeated multimodal runs. Publisher-declared dependencies and user choices have different lifetimes. A session-local choice supports another projector or a text-only launch with the same model. |

The Lab uses reference-based recall and explicit companion selection. The model store continues to admit artifacts, the runtime registry continues to authorize executables, and the exact server claim owns everything it uses.
