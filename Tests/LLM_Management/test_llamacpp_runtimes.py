import json
import os
from concurrent.futures import ThreadPoolExecutor

import pytest

pytestmark = pytest.mark.skipif(
    os.name != "posix", reason="Requires POSIX private files"
)


@pytest.fixture
def executable(tmp_path):
    file = tmp_path / "private-binary-name"
    file.write_bytes(b"llama build A")
    file.chmod(0o700)
    return file


def test_registration_selection_and_privacy_survive_restart(tmp_path, executable):
    from tldw_chatbook.LLM_Management.llamacpp_runtimes import RuntimeRepository

    root = tmp_path / "runtimes"
    repo = RuntimeRepository(root)
    assert repo.load().revision == 0
    assert not root.exists()
    ref = repo.register_custom(executable, expected_revision=0)
    assert repo.load().selected is None
    repo.select_next(ref, expected_revision=1)

    loaded = RuntimeRepository(root).load()
    assert loaded.revision == 2
    assert loaded.selected == ref
    assert loaded.records[0].ref == ref
    assert str(executable) not in repr(loaded)
    assert executable.name not in repr(loaded)
    assert (root / "registry.json").stat().st_mode & 0o777 == 0o600
    assert root.stat().st_mode & 0o777 == 0o700


def test_next_launch_rejects_replaced_file_and_retargeted_locator(tmp_path, executable):
    from tldw_chatbook.LLM_Management.llamacpp_runtimes import (
        RuntimeRegistryError,
        RuntimeRepository,
    )

    link = tmp_path / "selected-link"
    link.symlink_to(executable)
    repo = RuntimeRepository(tmp_path / "runtimes")
    original = repo.register_custom(link, expected_revision=0)

    moved = tmp_path / "replacement"
    moved.write_bytes(executable.read_bytes())
    moved.chmod(0o700)
    link.unlink()
    link.symlink_to(moved)
    assert repo.load().records[0].status == "changed"
    with pytest.raises(RuntimeRegistryError, match="changed"):
        repo.resolve_for_launch(original)

    replacement = repo.register_custom(link, expected_revision=1)
    assert replacement.runtime_id != original.runtime_id
    assert replacement.fingerprint == original.fingerprint
    old_time = moved.stat().st_mtime_ns
    moved.write_bytes(b"llama build B")
    os.utime(moved, ns=(old_time, old_time))
    with pytest.raises(RuntimeRegistryError, match="changed"):
        repo.resolve_for_launch(replacement)


def test_corrupt_or_missing_primary_needs_explicit_recovery(tmp_path, executable):
    from tldw_chatbook.LLM_Management.llamacpp_runtimes import (
        RuntimeRegistryError,
        RuntimeRepository,
    )

    root = tmp_path / "runtimes"
    repo = RuntimeRepository(root)
    ref = repo.register_custom(executable, expected_revision=0)
    repo.select_next(ref, expected_revision=1)
    primary = root / "registry.json"
    bad = b'{"version": 1, "version": 1}'
    primary.write_bytes(bad)

    with pytest.raises(RuntimeRegistryError):
        repo.register_custom(executable, expected_revision=0)
    assert primary.read_bytes() == bad
    recovered = repo.recover()
    assert recovered.revision > 2
    assert recovered.records[0].ref == ref
    assert recovered.selected is None

    primary.unlink()
    with pytest.raises(RuntimeRegistryError):
        repo.load()


def test_preserves_future_schema_and_refuses_stale_writes(tmp_path, executable):
    from tldw_chatbook.LLM_Management.llamacpp_runtimes import (
        RuntimeRegistryError,
        RuntimeRepository,
    )

    root = tmp_path / "runtimes"
    repo = RuntimeRepository(root)
    ref = repo.register_custom(executable, expected_revision=0)
    with pytest.raises(RuntimeRegistryError, match="changed"):
        RuntimeRepository(root).select_next(ref, expected_revision=0)
    assert repo.load().selected is None

    primary = root / "registry.json"
    future = json.loads(primary.read_text()) | {"version": 3}
    primary.write_text(json.dumps(future))
    with pytest.raises(RuntimeRegistryError, match="newer"):
        repo.recover()
    assert json.loads(primary.read_text()) == future


def test_concurrent_writes_use_revision_compare_and_swap(tmp_path, executable):
    from tldw_chatbook.LLM_Management.llamacpp_runtimes import (
        RuntimeRegistryError,
        RuntimeRepository,
    )

    root = tmp_path / "runtimes"
    first = RuntimeRepository(root).register_custom(executable, expected_revision=0)

    def write():
        repo = RuntimeRepository(root)
        try:
            repo.register_custom(executable, expected_revision=1)
        except RuntimeRegistryError:
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(lambda _: write(), range(2))) == [False, True]
    assert RuntimeRepository(root).load().records[0].ref == first


def test_unregister_refuses_open_process_claim_and_never_deletes_custom_file(
    tmp_path, executable
):
    from tldw_chatbook.LLM_Management.llamacpp_runtimes import (
        RuntimeRegistryError,
        RuntimeRepository,
    )

    root = tmp_path / "runtimes"
    repo = RuntimeRepository(root)
    ref = repo.register_custom(executable, expected_revision=0)
    pin = repo.resolve_for_launch(ref)
    try:
        with pytest.raises(RuntimeRegistryError, match="in use"):
            RuntimeRepository(root).unregister(ref, expected_revision=1)
    finally:
        pin.close()
    repo.unregister(ref, expected_revision=1)
    assert executable.read_bytes() == b"llama build A"
    assert repo.load().records == ()


def test_claim_survives_dead_owner_when_spawn_outcome_is_unknown(monkeypatch):
    from tldw_chatbook.Utils import local_process_pins as pins

    monkeypatch.setattr(pins, "_machine_boot", lambda: ("a" * 64, "1" * 64))
    begin = pins.ProcessPin.begin()
    monkeypatch.setattr(pins.psutil, "Process", lambda _pid: _missing_process(pins))
    assert not begin.can_retire()
    monkeypatch.setattr(pins, "_machine_boot", lambda: ("b" * 64, "2" * 64))
    assert not begin.can_retire()
    monkeypatch.setattr(pins, "_machine_boot", lambda: ("a" * 64, "2" * 64))
    assert begin.can_retire()


def _missing_process(pins):
    raise pins.psutil.NoSuchProcess(4242)


@pytest.mark.parametrize("payload", [b"{}", b'{"version":1}', b'{"version":true}'])
def test_incomplete_valid_json_cannot_be_treated_as_an_empty_registry(
    tmp_path, executable, payload
):
    from tldw_chatbook.LLM_Management.llamacpp_runtimes import (
        RuntimeRegistryError,
        RuntimeRepository,
    )

    repo = RuntimeRepository(tmp_path / "runtimes")
    ref = repo.register_custom(executable, expected_revision=0)
    repo.select_next(ref, expected_revision=1)
    primary = repo.root / "registry.json"
    primary.write_bytes(payload)
    with pytest.raises(RuntimeRegistryError):
        repo.load()
    with pytest.raises(RuntimeRegistryError):
        repo.register_custom(executable, expected_revision=0)
    assert primary.read_bytes() == payload
    assert repo.recover().records[0].ref == ref


def test_child_cleanup_keeps_the_store_it_acquired(tmp_path, executable, monkeypatch):
    from tldw_chatbook import config
    from tldw_chatbook.LLM_Management.llamacpp_runtimes import RuntimeRepository

    other = tmp_path / "other"
    other.mkdir(mode=0o700)
    monkeypatch.setattr(config, "get_user_data_dir", lambda: tmp_path)
    repo = RuntimeRepository()
    ref = repo.register_custom(executable, expected_revision=0)
    acquired_root = repo.root
    use = repo.resolve_for_launch(ref)
    marker = acquired_root / "claims" / f"{use.marker.claim_id}.json"
    assert marker.is_file()
    monkeypatch.setattr(config, "get_user_data_dir", lambda: other)
    use.close()
    assert not marker.exists()


def test_revalidates_locator_after_durable_spawn_intent(
    tmp_path, executable, monkeypatch
):
    from tldw_chatbook.LLM_Management import llamacpp_runtimes as module

    repo = module.RuntimeRepository(tmp_path / "runtimes")
    ref = repo.register_custom(executable, expected_revision=0)
    use = repo.resolve_for_launch(ref)
    original = module._write_model

    def write_then_change(path, value, limit=module._MAX_DOCUMENT, **kwargs):
        original(path, value, limit, **kwargs)
        executable.write_bytes(b"llama build B")

    with monkeypatch.context() as change:
        change.setattr(module, "_write_model", write_then_change)
        with pytest.raises(module.RuntimeRegistryError, match="changed"):
            use.prepare_spawn()
    use.close()


def test_full_registry_preserves_current_revision(tmp_path, executable):
    from uuid import uuid4

    from tldw_chatbook.LLM_Management.llamacpp_runtimes import (
        RuntimeRegistryError,
        RuntimeRepository,
    )

    repo = RuntimeRepository(tmp_path / "runtimes")
    ref = repo.register_custom(executable, expected_revision=0)
    repo.select_next(ref, expected_revision=1)
    primary = repo.root / "registry.json"
    full = json.loads(primary.read_bytes())
    entry = full["records"][0]
    for _ in range(63):
        full["records"].append(
            entry | {"ref": entry["ref"] | {"runtime_id": str(uuid4())}}
        )
    primary.write_text(json.dumps(full))
    original = primary.read_bytes()
    with pytest.raises(RuntimeRegistryError, match="limit"):
        repo.register_custom(executable, expected_revision=2)
    assert primary.read_bytes() == original
    assert repo.load().selected == ref


def test_exact_claim_close_does_not_wait_for_registry_writers(tmp_path, executable):
    from tldw_chatbook.LLM_Management.llamacpp_runtimes import RuntimeRepository

    repo = RuntimeRepository(tmp_path / "runtimes")
    ref = repo.register_custom(executable, expected_revision=0)
    use = repo.resolve_for_launch(ref)
    marker = repo.root / "claims" / f"{use.marker.claim_id}.json"
    with repo._lock(create=False):
        use.close()
    assert not marker.exists()
    assert repo.unregister(ref, expected_revision=1).records == ()


def test_prior_registry_help_requires_recheck_and_observe_is_read_only(
    tmp_path, executable
):
    import json

    from tldw_chatbook.LLM_Management.llamacpp_runtimes import RuntimeRepository

    repo = RuntimeRepository(tmp_path / "runtimes")
    ref = repo.register_custom(executable, expected_revision=0)
    repo.select_next(ref, expected_revision=1)
    path = repo.root / "registry.json"
    legacy = json.loads(path.read_text())
    legacy["records"][0]["build"] = "b100"
    legacy["records"][0]["flags"] = ["--help", "--ctx-size"]
    legacy["records"][0].pop("flags_complete", None)
    legacy["records"][0].pop("flash_attention_values", None)
    path.write_text(json.dumps(legacy))

    # Observation can refresh the Lab while an independent launch owns the lock.
    with repo._lock(create=False):
        observed = repo.observe()
    assert observed.selected == ref
    assert observed.records[0].build == "b100"
    assert observed.records[0].flags is None
    assert json.loads(path.read_text()) == legacy


def test_owned_executable_rejects_case_alias_for_manual_and_custom(tmp_path):
    from tldw_chatbook.LLM_Management.llamacpp_runtimes import (
        RuntimeRegistryError,
        RuntimeRepository,
    )

    root = tmp_path / "runtimes"
    root.mkdir(mode=0o700)
    binary = root / "llama-server"
    binary.write_bytes(b"owned")
    binary.chmod(0o700)
    alias = tmp_path / "RUNTIMES" / binary.name
    if not alias.exists():
        pytest.skip("Requires a case-insensitive volume")
    assert alias.samefile(binary)
    repo = RuntimeRepository(root)
    with pytest.raises(RuntimeRegistryError, match="owned runtime"):
        repo.refuse_owned_path(alias)
    with pytest.raises(RuntimeRegistryError, match="owned runtime"):
        repo.register_custom(alias, expected_revision=0)
