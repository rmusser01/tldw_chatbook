"""Selection state and read-side view model for the Evals workbench.

``EvalsSelection`` is the single source of truth for what the detail and
inspector panes show and what the primary action does. ``EvalsViewModel`` is
the read side: it translates ``EvalsDB`` rows into the shapes the library
rail and panes render. Neither imports any Textual widget -- this module is
pure data/read logic, kept separate from ``library_rail.py`` and
``evals_screen.py`` so the selection model can be reasoned about (and
unit-tested) without mounting anything.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional

from ...DB.Evals_DB import EvalsDB
from ...Evals.character_probe.storage import is_character_bench, is_probe_set
from ...Evals.word_bench.models import PreflightResult
from ...Evals.word_bench.storage import BENCH_TYPE, load_run_preflight

SelectionKind = Literal[
    "none",
    "bench",
    "classic",
    "character_bench",
    "skill_eval_bench",
    "dataset",
    "run_group",
]

#: EvalsDB.list_tasks/list_datasets/list_runs all page; the Evals workbench
#: has no pagination UI yet, so each read pulls a generous single page
#: rather than the library defaults (100) that would silently hide older
#: rows in an install with more than a handful of benches.
_LIST_LIMIT = 500


@dataclass(frozen=True)
class EvalsSelection:
    """What the library rail currently has selected.

    ``kind="none"`` (the default) is the screen's initial state and
    whatever a stale/deleted id degrades to -- panes and the primary action
    key off ``kind`` first, ``id`` second.
    """

    kind: SelectionKind = "none"
    id: Optional[str] = None


class EvalsViewModel:
    """Read side for the Evals library rail and panes.

    Wraps a single ``EvalsDB`` handle -- or ``None``, when the app's
    evaluation service failed to wire (see ``EvalsScreen._resolve_db``) --
    and exposes the four collections the rail and panes render. Every
    method degrades to an empty list rather than raising when ``db`` is
    ``None``, so a broken evaluation service still renders an (empty)
    workbench instead of crashing the whole Evals destination.
    """

    def __init__(self, db: Optional[EvalsDB]) -> None:
        self._db = db

    @property
    def db(self) -> Optional[EvalsDB]:
        """The wrapped handle, for read-only widgets (``bench_editor.py``,
        ``inspector.py``) that need calls this view model doesn't itself
        expose (``load_bench``, ``get_model``) -- rather than each widget
        resolving its own second handle from ``app_instance``."""
        return self._db

    def _all_tasks(self) -> list[dict[str, Any]]:
        if self._db is None:
            return []
        return self._db.list_tasks(limit=_LIST_LIMIT)

    @staticmethod
    def _is_word_bench(task: dict[str, Any]) -> bool:
        return (task.get("config_data") or {}).get("bench_type") == BENCH_TYPE

    def benches(self) -> list[dict[str, Any]]:
        """Word benches: ``eval_tasks`` rows tagged ``bench_type == "word_bench"``.

        See ``word_bench/storage.py``'s module docstring: a bench IS an
        ``eval_tasks`` row (``task_type="logprob"``), discriminated by
        ``config_data.bench_type`` rather than a dedicated table.
        """
        return [task for task in self._all_tasks() if self._is_word_bench(task)]

    def classic_tasks(self) -> list[dict[str, Any]]:
        """Non-word-bench, non-skill-eval ``eval_tasks`` rows (pre-word-bench
        classic tasks plus character-probe benches).

        Skill-eval benches (``bench_type == "skill_eval"``) are excluded so
        they render in their own ``─ skill evals ─`` subgroup rather than
        being mislabelled under ``─ classic ─``. Character-probe benches
        remain a subset of this list (see ``character_benches()`` below).
        """
        from ...Evals.skill_eval.storage import is_skill_eval_bench

        return [
            task
            for task in self._all_tasks()
            if not self._is_word_bench(task) and not is_skill_eval_bench(task)
        ]

    def non_word_tasks(
        self,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Partition non-word-bench tasks into ``(classic_tasks, skill_evals)``
        in a single ``list_tasks`` read for ``LibraryRail._benches_section``.

        Returns:
            ``(classic_tasks, skill_eval_benches)``, where ``classic_tasks``
            matches :meth:`classic_tasks` (including character benches) and
            ``skill_eval_benches`` matches :meth:`skill_eval_benches`.
        """
        from ...Evals.skill_eval.storage import is_skill_eval_bench

        classic: list[dict[str, Any]] = []
        skill_evals: list[dict[str, Any]] = []
        for task in self._all_tasks():
            if self._is_word_bench(task):
                continue
            if is_skill_eval_bench(task):
                skill_evals.append(task)
            else:
                classic.append(task)
        return classic, skill_evals

    def character_benches(self) -> list[dict[str, Any]]:
        """Character-probe benches: ``eval_tasks`` rows tagged
        ``bench_type == "character_probe"`` (``character_probe.storage.
        BENCH_TYPE``).

        A subset of ``classic_tasks()`` (see that method's own note) --
        this is a separate read for callers (the character-probe bench
        editor and detail pane) that want exactly this kind of row without
        also getting genuinely-classic pre-word-bench tasks.

        Returns:
            list[dict[str, Any]]: Matching rows, in ``_all_tasks()``'s own
            order, or an empty list when the evaluation service is
            unavailable.
        """
        return [task for task in self._all_tasks() if is_character_bench(task)]

    def skill_eval_benches(self) -> list[dict[str, Any]]:
        """Skill-eval benches: eval_tasks rows tagged bench_type == "skill_eval"."""
        from ...Evals.skill_eval.storage import is_skill_eval_bench

        return [task for task in self._all_tasks() if is_skill_eval_bench(task)]

    def skill_eval_bench_by_id(self, bench_id: str) -> Optional[dict[str, Any]]:
        if not bench_id or self._db is None:
            return None
        row = self._db.get_task(bench_id)
        from ...Evals.skill_eval.storage import is_skill_eval_bench

        return row if is_skill_eval_bench(row) else None

    def skill_eval_targets(self) -> list[dict[str, Any]]:
        """``eval_models`` rows whose provider can actually dispatch a chat.

        Qodo F4: the picker used to list EVERY row, but a skill-eval run
        routes every call through ``chat_api_call``'s
        ``API_CALL_HANDLERS`` dispatch -- keyless local aliases (e.g.
        ``local_transformers``) pass provider READINESS yet have no chat
        handler, so picking one doomed the run at its first call. Filtered
        to providers with a registered handler, normalized exactly the way
        dispatch normalizes (lowercased provider name).

        Returns:
            list[dict[str, Any]]: Handler-dispatchable model rows, newest
            first (``EvalsDB.list_models``'s own ordering), or ``[]`` if
            no evaluation database is wired.
        """
        if self._db is None:
            return []
        # Deferred, mirroring this class's other cross-package reads:
        # Chat_Functions is a heavy module no other Evals read pulls in.
        from ...Chat.Chat_Functions import API_CALL_HANDLERS

        return self._db.list_models(limit=200, providers=tuple(API_CALL_HANDLERS))

    def datasets(self) -> list[dict[str, Any]]:
        if self._db is None:
            return []
        return self._db.list_datasets(limit=_LIST_LIMIT)

    def probe_sets(self) -> list[dict[str, Any]]:
        """Datasets holding probes rather than snippets.

        A subset of ``datasets()`` -- every probe set IS a dataset row
        (see ``character_probe.storage.save_probe_set``), so this adds no
        new read, only the ``is_probe_set`` filter.

        Returns:
            list[dict[str, Any]]: Matching dataset rows, in ``datasets()``'s
            own order, or an empty list when the evaluation service is
            unavailable.
        """
        return [row for row in self.datasets() if is_probe_set(row)]

    def word_bench_datasets(self) -> list[dict[str, Any]]:
        """Datasets holding snippets rather than probes -- ``datasets()``
        minus ``probe_sets()``, mirroring that method's own "no new read,
        only a filter" shape.

        Whole-branch review Important 3: ``library_rail.py``'s "+ New
        bench" used to bind a WORD bench to whatever dataset was currently
        selected (or the newest one) out of ``datasets()`` directly --
        including a probe set, since that method draws no distinction.
        Importing a probe set leaves it selected AND newest (see
        ``ProbeSetDetail``'s own module docstring for the sibling defect
        this shares a root cause with), so the very next "+ New bench"
        press after an import created a word bench pointed at a probe set
        with zero real snippets. Both the button's enabled state
        (``LibraryRail._new_bench_actions``) and its bind target
        (``LibraryRail._create_new_bench``) now read this method instead
        of ``datasets()`` directly, so a probe set can never satisfy
        either.

        Returns:
            list[dict[str, Any]]: Matching dataset rows, in ``datasets()``'s
            own order, or an empty list when the evaluation service is
            unavailable.
        """
        return [row for row in self.datasets() if not is_probe_set(row)]

    def character_cards(self, chacha_db: Any) -> list[dict[str, Any]]:
        """Character cards for the picker (``card_picker.py``'s
        ``CardPicker``), ordered by name.

        Takes an explicit ``chacha_db`` handle rather than reading one off
        ``self._db`` -- character cards live in ``ChaChaNotes_DB``, a
        different database from the ``EvalsDB`` this view model otherwise
        wraps (see ``card_picker.py``'s own module docstring). The caller
        (the character-bench editor screen) owns resolving that second
        handle; this method only shapes the read the same empty-safe way
        every other method on this class does.

        Args:
            chacha_db: A ``CharactersRAGDB``-shaped handle, or None when the
                character database is unavailable.

        Returns:
            list[dict[str, Any]]: Card rows, or an empty list when no handle
            was supplied.
        """
        if chacha_db is None:
            return []
        return list(chacha_db.list_character_cards(limit=_LIST_LIMIT))

    def llama_targets(self) -> list[dict[str, Any]]:
        """Configured ``llama_cpp`` ``eval_models`` rows -- what the bench
        editor's Add-target picker offers (task-1482 Task 6).

        Narrowed to ``llama_cpp`` for the same reason ``sample_bench.py``'s
        own module docstring gives for its target resolution:
        ``WordBenchCaptureClient`` needs an OpenAI-compatible completions
        endpoint at a bare root, and ``llama_cpp`` is the only provider
        whose config convention matches that shape and is fixture-verified
        -- offering a target this workbench cannot actually run against
        would be worse than not offering it at all. A pre-existing
        ``eval_models`` row of any OTHER provider is still usable as a
        bench target (nothing here removes one already wired on), it is
        simply never something this picker lets a user ADD.

        Empty-safe like every other read on this class, so a caller needs
        no ``db is None`` branch of its own.

        Returns:
            ``eval_models`` rows (``id``/``name``/``provider``/``model_id``
            among their keys) whose ``provider`` is ``"llama_cpp"``, newest
            first (``EvalsDB.list_models``'s own ordering) -- or ``[]`` if
            no evaluation database is wired, or none are configured.
        """
        if self._db is None:
            return []
        # task-1612: `limit=_LIST_LIMIT` (500), not `list_models`'s own
        # default of 100 -- every other read on this class already passes
        # `_LIST_LIMIT` for the reason its own module-level docstring
        # gives (no pagination UI yet). Silently capping at 100 here would
        # let a busy install's older llama_cpp targets fall off the Add
        # picker with no visible sign anything was truncated.
        return self._db.list_models(provider="llama_cpp", limit=_LIST_LIMIT)

    def run_groups(self) -> list[dict[str, Any]]:
        """One row per distinct ``run_group_id``, newest run first.

        A word bench run (see ``word_bench/storage.create_run_group``)
        always shares one ``run_group_id`` across N per-target ``eval_runs``
        rows; this pivots ``list_runs()`` back into one selectable row per
        group. Runs with no ``run_group_id`` (never grouped) are not
        selectable here -- there is nothing for a "run_group" selection to
        resolve to.

        Each row also carries a rolled-up ``"status"`` (TASK-1480): the
        rail's run-row label needs one status per GROUP, but the DB tracks
        status per per-target run, and those can genuinely disagree --
        ``46d56f371``/``da4967a7a`` wired the primary action to a live
        ``WordBenchRunner`` pass (``runner.py`` moves each run
        pending -> running -> completed/cancelled independently), so a
        group composing mid-run can have one target still "running" while
        another has already finished. Precedence, computed in this same
        pivot pass so it never re-reads ``list_runs()``: any run
        "running" makes the whole group "running"; else any run
        "cancelled" **or run-level "failed"** (the ``eval_runs.status``
        CHECK constraint allows ``"failed"`` even though
        ``WordBenchRunner`` never writes it -- handled defensively anyway)
        makes it "cancelled"; else "completed". A "pending" run with
        nothing running/cancelled/failed alongside it also falls through
        to "completed" -- there is no rail glyph for "queued but never
        started".

        TASK-1480 amendment (user-directed, reversing this method's
        original "completed always renders the done glyph" ruling): a
        "completed" group additionally carries ``"all_cells_failed"`` --
        ``True`` iff the group has captured at least one cell AND every
        captured cell errored, so the rail can distinguish a run that
        finished with real results from one that finished with nothing
        but failures (a genuinely different outcome the old single
        "completed" bucket couldn't represent). A group with zero
        captured cells is ``False`` here (vacuously -- nothing failed),
        never treated as "all failed". This reads
        ``EvalsDB.run_group_cell_failure_counts()`` -- ONE extra query for
        the whole call, not one per group (see that method's own
        docstring for why a per-cell JSON payload check can't be done any
        cheaper without it).
        """
        if self._db is None:
            return []
        groups: dict[str, dict[str, Any]] = {}
        order: list[str] = []
        for run in self._db.list_runs(limit=_LIST_LIMIT):
            group_id = run.get("run_group_id")
            if not group_id:
                continue
            group = groups.get(group_id)
            if group is None:
                group = {
                    "id": group_id,
                    "task_id": run.get("task_id"),
                    "task_name": run.get("task_name"),
                    "created_at": run.get("created_at"),
                    "run_count": 0,
                    "_has_running": False,
                    "_has_blocked": False,
                }
                groups[group_id] = group
                order.append(group_id)
            group["run_count"] += 1
            run_status = run.get("status")
            if run_status == "running":
                group["_has_running"] = True
            elif run_status in ("cancelled", "failed"):
                group["_has_blocked"] = True

        # One aggregate query for every group in this call, never a
        # per-group query loop (see the DB method's own docstring).
        failure_counts = self._db.run_group_cell_failure_counts()

        results: list[dict[str, Any]] = []
        for group_id in order:
            group = groups[group_id]
            has_running = group.pop("_has_running")
            has_blocked = group.pop("_has_blocked")
            if has_running:
                group["status"] = "running"
                group["all_cells_failed"] = False
            elif has_blocked:
                group["status"] = "cancelled"
                group["all_cells_failed"] = False
            else:
                group["status"] = "completed"
                total_cells, errored_cells = failure_counts.get(group_id, (0, 0))
                group["all_cells_failed"] = (
                    total_cells > 0 and errored_cells == total_cells
                )
            results.append(group)
        return results

    def library_is_empty(self) -> bool:
        """Whether the whole workbench library -- benches, classic tasks,
        datasets, and run groups -- is genuinely empty.

        TASK-1076 review (Qodo): ``EvalsScreen._empty_detail_text()`` used
        to answer this by calling ``benches()`` and ``classic_tasks()``
        back to back -- each independently re-running
        ``EvalsDB.list_tasks(limit=500)`` via its own ``_all_tasks()``
        call -- plus a further ``datasets()`` and ``run_groups()`` read on
        top, all from a compose path that reruns on every selection change
        (``EvalsScreen.select()`` -> ``refresh(recompose=True)``). This
        method reads tasks ONCE and derives both bench and classic-task
        emptiness from that single read: either kind existing on its own
        is enough to make the library non-empty, so no bench/classic split
        is actually needed to answer this yes/no question, only a single
        pass over the one page of rows.

        Datasets use a ``limit=1`` existence check instead of a full page:
        exactly equivalent to ``bool(datasets())`` here, since
        ``list_datasets`` applies no row-shaping beyond the same
        ``deleted_at`` filter -- a matching row at position 1 proves the
        collection is non-empty just as well as a full 500-row page would.

        Run groups still go through ``run_groups()`` rather than a raw
        ``list_runs(limit=1)``: unlike datasets, that would NOT be
        equivalent -- ``run_groups()`` deliberately excludes runs with no
        ``run_group_id`` (see its own docstring), which ``list_runs``
        alone does not filter. Trading correctness for a cheaper query the
        DB API doesn't actually support for this shape is exactly the kind
        of behaviour change this fix must not make.

        Returns:
            ``True`` iff no benches, no classic tasks, no datasets, and no
            run groups exist (or ``db`` is unavailable).
        """
        if self._db is None:
            return True
        tasks = self._all_tasks()
        if any(self._is_word_bench(task) for task in tasks):
            return False
        if any(not self._is_word_bench(task) for task in tasks):
            return False
        if self._db.list_datasets(limit=1):
            return False
        if self.run_groups():
            return False
        return True

    def bench_by_id(self, bench_id: str) -> Optional[dict[str, Any]]:
        for bench in self.benches():
            if bench.get("id") == bench_id:
                return bench
        return None

    def classic_task_by_id(self, task_id: str) -> Optional[dict[str, Any]]:
        for task in self.classic_tasks():
            if task.get("id") == task_id:
                return task
        return None

    def character_bench_by_id(self, bench_id: str) -> Optional[dict[str, Any]]:
        """The character-probe bench row named ``bench_id``, or ``None``.

        Mirrors ``bench_by_id``/``classic_task_by_id`` exactly, just scoped
        to ``character_benches()`` -- the selection-kind-specific lookup
        ``EvalsScreen`` uses for a ``"character_bench"`` selection (see
        ``library_rail.py``'s own routing of a character-probe row to that
        kind, distinct from a genuinely classic task's ``"classic"``).
        """
        for bench in self.character_benches():
            if bench.get("id") == bench_id:
                return bench
        return None

    def dataset_by_id(self, dataset_id: str) -> Optional[dict[str, Any]]:
        for dataset in self.datasets():
            if dataset.get("id") == dataset_id:
                return dataset
        return None

    def run_group_by_id(self, run_group_id: str) -> Optional[dict[str, Any]]:
        for group in self.run_groups():
            if group.get("id") == run_group_id:
                return group
        return None

    def latest_run_group_for_bench(self, bench_id: str) -> Optional[dict[str, Any]]:
        """The bench's most recent run group, or ``None`` if it has never
        run. ``run_groups()`` is already newest-group-first (see its own
        docstring), so the first match is the latest."""
        for group in self.run_groups():
            if group.get("task_id") == bench_id:
                return group
        return None

    def preflight_for_bench(self, bench_id: str) -> dict[str, PreflightResult]:
        """Per-target readiness from the bench's most recent run snapshot.

        Reads ``word_bench.storage.load_run_preflight``'s stored verdicts
        rather than re-running preflight: a fresh preflight call from a
        render path would fire network requests on every selection change
        and could disagree with the verdict the run itself used (see
        ``runner.RunOutcome``'s own docstring). A bench that has never run
        has no snapshot, so this degrades to ``{}`` -- callers render an
        un-preflighted state for every target rather than treating an
        empty mapping as "all blocked".

        Uses ``load_run_preflight``, not ``load_grid``: the latter also
        pages and JSON-decodes every ``eval_results`` row for every run in
        the group just to reach this same snapshot field, discarding
        everything else it read. This method itself is also resolved once
        per selection by ``EvalsScreen`` (see its ``_preflight_for_
        selection``) and threaded into both the bench editor and the
        readiness inspector, rather than each pane calling this a second
        time on the same render.
        """
        if self._db is None:
            return {}
        group = self.latest_run_group_for_bench(bench_id)
        if group is None:
            return {}
        try:
            return load_run_preflight(self._db, group["id"])
        except ValueError:
            # The run group vanished between listing it and loading it
            # (e.g. concurrent deletion) -- render un-preflighted rather
            # than raising out of a compose().
            return {}

    def runs_for_task(self, task_id: str) -> list[dict[str, Any]]:
        """A task's run history, newest first -- used by the classic-task
        read-only detail pane. Unlike ``run_groups()`` this returns every
        run row, not one row per group: classic tasks have no run-group
        concept (word bench is the only bench type that groups runs)."""
        if self._db is None:
            return []
        return self._db.list_runs(task_id=task_id, limit=_LIST_LIMIT)
