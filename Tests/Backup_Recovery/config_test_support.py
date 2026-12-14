"""Fresh actual config modules for tests selecting a new independent profile."""

import importlib.util
import sys
from collections.abc import Callable, Iterable, MutableMapping
from dataclasses import dataclass
from pathlib import Path
from types import FunctionType, ModuleType
from typing import Any

import pytest

_CONFIG_SOURCE_INSTALLS: list[tuple[ModuleType, ModuleType, set[str]]] = []


@dataclass(frozen=True)
class StaleConfigBinding:
    """One module attribute still bound to a retired ``tldw_chatbook.config`` source."""

    module_name: str
    attribute: str
    symbol: str
    retired_source_id: int


class StaleConfigBindingError(RuntimeError):
    """Raised when loaded modules still hold retired ``tldw_chatbook.config`` bindings."""

    def __init__(self, bindings: Iterable[StaleConfigBinding]) -> None:
        self.bindings = tuple(bindings)
        lines = [
            "Stale tldw_chatbook.config bindings remain after select_config_source():",
            *[
                f"  - {item.module_name}.{item.attribute} -> config.{item.symbol}"
                for item in self.bindings
            ],
            "Pass the affected module(s) to select_config_source(..., mod) or "
            "use rebind_modules=(...) to rebind them to the active config source.",
        ]
        super().__init__("\n".join(lines))


class _AddedStartups(dict):
    """Startup admissions selections added: lease -> ``_startups`` key.

    TASK-39059: a selection's config import admits its own bootstrap root,
    once per fresh HOME, and holds it until exit. ``install_config_source``
    enters each lease with ``monkeypatch.setitem``, whose undo deletes a new
    key; the delete releases the admission while ``_startups`` still holds
    that lease, so one a test already popped (``bound_config``) is left alone.
    """

    def __delitem__(self, lease) -> None:
        from tldw_chatbook.Backup_Recovery import storage_admission as storage

        key = self.pop(lease)
        with storage._lock:
            if storage._startups.get(key) is not lease:
                return
            del storage._startups[key]
        lease.close()


_ADDED_STARTUPS = _AddedStartups()


def install_config_source(monkeypatch):
    """Import a real selected source, preserving existing participant registries.

    The startup admission the import adds is released when ``monkeypatch``
    is undone; one it did not add stays.
    """
    import tldw_chatbook
    from tldw_chatbook import config
    from tldw_chatbook.Backup_Recovery import storage_admission as storage

    existing_consumers = {
        name for name in sys.modules if name.startswith("tldw_chatbook.")
    }
    spec = importlib.util.spec_from_file_location(config.__name__, config.__file__)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    monkeypatch.setattr(tldw_chatbook, "config", module)
    _CONFIG_SOURCE_INSTALLS.append((config, module, existing_consumers))
    with storage._lock:
        startups = dict(storage._startups)
    try:
        spec.loader.exec_module(module)
    finally:
        with storage._lock:
            added = [
                (lease, key)
                for key, lease in storage._startups.items()
                if startups.get(key) is not lease
            ]
        for lease, key in added:
            monkeypatch.setitem(_ADDED_STARTUPS, lease, key)
    return module


def _retired_config_modules(source: ModuleType) -> list[ModuleType]:
    """Return every retired config module tracked in ``_CONFIG_SOURCE_INSTALLS``."""
    retired: list[ModuleType] = []
    seen: set[int] = {id(source)}
    for previous, selected, _existing in _CONFIG_SOURCE_INSTALLS:
        for candidate in (previous, selected):
            if id(candidate) not in seen:
                seen.add(id(candidate))
                retired.append(candidate)
    return retired


def _retired_config_symbol_map(
    source: ModuleType,
) -> dict[int, tuple[Any, str, int]]:
    """Map object ids of retired config modules and their symbols to metadata.

    Returns:
        Mapping of ``id(retired_obj)`` to ``(retired_obj, symbol, retired_source_id)``.
    """
    symbol_map: dict[int, tuple[Any, str, int]] = {}
    source_name = source.__name__
    for retired in _retired_config_modules(source):
        retired_id = id(retired)
        symbol_map[retired_id] = (retired, "<module>", retired_id)
        retired_vars = vars(retired)
        for attr_name, value in retired_vars.items():
            if not isinstance(value, (FunctionType, type)):
                continue
            if getattr(value, "__module__", None) != source_name:
                continue
            dunder_name = getattr(value, "__name__", None)
            symbol = (
                dunder_name
                if (dunder_name and retired_vars.get(dunder_name) is value)
                else attr_name
            )
            existing = symbol_map.get(id(value))
            if existing is None or attr_name == symbol:
                symbol_map[id(value)] = (value, symbol, retired_id)
    return symbol_map


def _matches_module_prefix(name: str, prefix: str) -> bool:
    if prefix.endswith("."):
        return name.startswith(prefix)
    return name == prefix or name.startswith(prefix + ".")


def _resolve_target_modules(
    source: ModuleType,
    *,
    targets: ModuleType | str | Iterable[ModuleType | str] | None,
    prefixes: tuple[str, ...],
) -> list[ModuleType]:
    """Resolve candidate loaded modules, excluding ``source`` and retired config modules."""
    excluded_ids = {id(source), *(id(mod) for mod in _retired_config_modules(source))}
    resolved: list[ModuleType] = []
    seen_ids: set[int] = set()

    def _add(mod: ModuleType) -> None:
        mod_id = id(mod)
        if mod_id in excluded_ids or mod_id in seen_ids:
            return
        seen_ids.add(mod_id)
        resolved.append(mod)

    if targets is None:
        for name, mod in tuple(sys.modules.items()):
            if not isinstance(mod, ModuleType):
                continue
            if any(_matches_module_prefix(name, prefix) for prefix in prefixes):
                _add(mod)
        return resolved

    normalized_targets: Iterable[ModuleType | str] = (
        (targets,) if isinstance(targets, (str, ModuleType)) else targets
    )
    loaded_modules = tuple(sys.modules.items())
    for target in normalized_targets:
        if isinstance(target, ModuleType):
            _add(target)
        elif isinstance(target, str):
            for name, mod in loaded_modules:
                if isinstance(mod, ModuleType) and _matches_module_prefix(name, target):
                    _add(mod)
        else:
            raise TypeError(
                f"Expected ModuleType or module prefix str, got {type(target).__name__}"
            )
    return resolved


def find_stale_config_bindings(
    source: ModuleType,
    *,
    targets: ModuleType | str | Iterable[ModuleType | str] | None = None,
    prefixes: tuple[str, ...] = ("tldw_chatbook.",),
) -> list[StaleConfigBinding]:
    """Return every loaded module attribute still bound to a retired config source.

    Args:
        source: Active config module returned by :func:`select_config_source`.
        targets: Optional explicit modules or dotted module/package prefixes to
            scan. When ``None``, scans all loaded ``sys.modules`` matching
            ``prefixes``.
        prefixes: Package prefixes used when ``targets`` is ``None``.

    Returns:
        Deterministic sorted list of :class:`StaleConfigBinding` entries.
    """
    symbol_map = _retired_config_symbol_map(source)
    if not symbol_map:
        return []

    findings: list[StaleConfigBinding] = []
    for mod in _resolve_target_modules(source, targets=targets, prefixes=prefixes):
        module_name = getattr(mod, "__name__", "<unnamed>")
        for attr, value in tuple(vars(mod).items()):
            entry = symbol_map.get(id(value))
            if entry is not None and value is entry[0]:
                findings.append(
                    StaleConfigBinding(
                        module_name=module_name,
                        attribute=attr,
                        symbol=entry[1],
                        retired_source_id=entry[2],
                    )
                )
    findings.sort(
        key=lambda item: (
            item.module_name,
            item.attribute,
            item.symbol,
            item.retired_source_id,
        )
    )
    return findings


def assert_no_stale_config_bindings(
    source: ModuleType,
    *targets: ModuleType | str,
    prefixes: tuple[str, ...] = ("tldw_chatbook.",),
) -> None:
    """Raise :class:`StaleConfigBindingError` if any scanned module stays stale.

    Args:
        source: Active config module returned by :func:`select_config_source`.
        *targets: Optional explicit modules or dotted module/package prefixes to
            check. When omitted, scans all loaded ``sys.modules`` matching
            ``prefixes``.
        prefixes: Package prefixes used when no ``targets`` are passed.

    Raises:
        StaleConfigBindingError: If one or more stale bindings are found.
    """
    stale = find_stale_config_bindings(
        source,
        targets=targets if targets else None,
        prefixes=prefixes,
    )
    if stale:
        raise StaleConfigBindingError(stale)


def _rebind_namespace_items(
    items: Iterable[tuple[str, Any]],
    source: ModuleType,
    apply_binding: Callable[[str, Any], None],
    symbol_map: dict[int, tuple[Any, str, int]],
) -> int:
    rebound = 0
    for name, value in items:
        entry = symbol_map.get(id(value))
        if entry is None or value is not entry[0]:
            continue
        symbol = entry[1]
        if symbol == "<module>":
            if value is not source:
                apply_binding(name, source)
                rebound += 1
        else:
            replacement = getattr(source, symbol, None)
            if replacement is not None and replacement is not value:
                apply_binding(name, replacement)
                rebound += 1
    return rebound


def select_config_source(
    monkeypatch: pytest.MonkeyPatch,
    path: str | Path | None,
    *namespaces: MutableMapping[str, Any] | ModuleType,
    rebind_modules: ModuleType | str | Iterable[ModuleType | str] = (),
    check_stale: bool | ModuleType | str | Iterable[ModuleType | str] = (),
    fail_on_empty_namespace: bool = False,
) -> ModuleType:
    """Select one independent test source and bind only explicit consumers.

    Call this before patching config behavior or creating its consumers. Later
    environment changes still hit the real source-selection guard. No live
    participant registry or unrelated imported module is reset.

    Args:
        monkeypatch: Owns environment, module and explicit binding restoration.
        path: Config file to select, or None to use the environment's default.
        namespaces: Explicit test/adapter mappings or ``ModuleType`` objects
            whose config imports should bind to the fresh source.
        rebind_modules: Optional module, dotted module/package prefix, or
            iterable of modules/prefixes in ``sys.modules`` whose retired
            config bindings should be rebound via ``monkeypatch.setattr``.
        check_stale: ``True`` to assert no loaded ``tldw_chatbook.*`` module
            retains retired config bindings, or a module / prefix / iterable of
            modules & prefixes to verify with
            :func:`assert_no_stale_config_bindings`.
        fail_on_empty_namespace: When ``True``, raise ``ValueError`` if any
            explicitly passed entry in ``namespaces`` rebound zero config
            bindings.

    Returns:
        The actual config module imported under the selected profile.

    Raises:
        RecoveryRequired: If the selected profile fails config admission.
        PrivatePathError: If the config file or parent fails private-path checks.
        StaleConfigBindingError: If ``check_stale`` finds retired bindings.
        ValueError: If ``fail_on_empty_namespace`` is ``True`` and a passed
            namespace had zero config bindings.
    """
    if path is None:
        monkeypatch.delenv("TLDW_CONFIG_PATH", raising=False)
    else:
        monkeypatch.setenv("TLDW_CONFIG_PATH", str(path))
    source = install_config_source(monkeypatch)
    symbol_map = _retired_config_symbol_map(source)
    for namespace in namespaces:
        if isinstance(namespace, ModuleType):
            rebound = _rebind_namespace_items(
                tuple(vars(namespace).items()),
                source,
                lambda attr, val, mod=namespace: monkeypatch.setattr(mod, attr, val),
                symbol_map,
            )
            label = f"module {namespace.__name__!r}"
        elif isinstance(namespace, MutableMapping):
            rebound = _rebind_namespace_items(
                tuple(namespace.items()),
                source,
                lambda key, val, mapping=namespace: monkeypatch.setitem(
                    mapping, key, val
                ),
                symbol_map,
            )
            label = f"namespace {namespace.get('__name__', '<mapping>')!r}"
        else:
            raise TypeError(
                "Expected MutableMapping or ModuleType in namespaces, "
                f"got {type(namespace).__name__}"
            )
        if fail_on_empty_namespace and rebound == 0:
            raise ValueError(
                f"select_config_source() rebound 0 config bindings in {label}; "
                "verify the passed namespace imports tldw_chatbook.config symbols."
            )

    if rebind_modules:
        for mod in _resolve_target_modules(
            source, targets=rebind_modules, prefixes=()
        ):
            _rebind_namespace_items(
                tuple(vars(mod).items()),
                source,
                lambda attr, val, target=mod: monkeypatch.setattr(target, attr, val),
                symbol_map,
            )

    if check_stale is True:
        assert_no_stale_config_bindings(source)
    elif check_stale and check_stale is not False:
        stale_targets = (
            (check_stale,)
            if isinstance(check_stale, (str, ModuleType))
            else tuple(check_stale)
        )
        if stale_targets:
            assert_no_stale_config_bindings(source, *stale_targets)
    return source


def restore_config_source_consumers() -> None:
    """Restore exact config module, function and class imports from selections.

    Run after fixture teardown restores monkeypatches, so explicit consumer
    undo cannot reinstall a retired source. Reverse installation order handles
    nested selections; only new application module namespaces are examined.
    Live resources must have completed their existing teardown first.
    """
    installs = _CONFIG_SOURCE_INSTALLS[:]
    _CONFIG_SOURCE_INSTALLS.clear()
    for previous, selected, existing_consumers in reversed(installs):
        replacements = {id(selected): (selected, previous)}
        for name, value in vars(selected).items():
            if (
                isinstance(value, (FunctionType, type))
                and value.__module__ == selected.__name__
                and name in vars(previous)
            ):
                replacements[id(value)] = (value, vars(previous)[name])
        for name, consumer in tuple(sys.modules.items()):
            if (
                not name.startswith("tldw_chatbook.")
                or name in existing_consumers
                or not isinstance(consumer, ModuleType)
                or consumer is selected
            ):
                continue
            for binding, value in tuple(vars(consumer).items()):
                replacement = replacements.get(id(value))
                if replacement is not None and value is replacement[0]:
                    setattr(consumer, binding, replacement[1])
