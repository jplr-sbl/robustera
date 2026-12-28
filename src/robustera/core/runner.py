"""Run orchestration: baseline -> sweeps -> budgeted search -> shrinking -> atlas ->
locked confirmation on independent data -> decision.

Scientific safeguards implemented here:

* search uses only the *search* split; the confirmation family (which scenarios will be
  tested on the holdout) is **locked** — and its SHA-256 recorded — before any holdout
  prediction is made;
* confirmation uses one-sided bootstrap tests of ``H1: g(s) < 0`` with a family-wise
  multiplicity correction (Holm by default);
* observed evidence, surrogate predictions and unknown regions are reported separately.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
import warnings
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from robustera._version import __version__
from robustera.adapters.base import BaseAdapter
from robustera.core.atlas import build_atlas
from robustera.core.budget import BudgetTracker
from robustera.core.data import EvalData, Table, TabularSchema, split_overlap
from robustera.core.environment import environment_info
from robustera.core.errors import InvalidRunSpecError, MetricUnavailable, RobusteraWarning
from robustera.core.evaluator import EvaluationRecord, Evaluator, error_sentinel, is_failure
from robustera.core.result import RunResult
from robustera.core.rng import derive_rng
from robustera.core.runspec import RunSpec
from robustera.metrics.functional import stress_auc
from robustera.metrics.registry import default_metrics
from robustera.metrics.subgroup import locked_subgroups, subgroup_metrics
from robustera.scenarios.spec import ScenarioSpace, ScenarioSpec
from robustera.search.base import SEARCHERS, History
from robustera.search.shrink import shrink_failure
from robustera.stats.bootstrap import one_sided_pvalue, resampling_unit
from robustera.stats.multiplicity import adjust, min_bootstrap_replicates
from robustera.stats.paired import paired_difference

ProgressFn = Callable[[EvaluationRecord], None]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def build_space(spec: RunSpec) -> ScenarioSpace:
    return ScenarioSpace(
        steps=spec.space.steps, constraints=spec.space.constraints, cost=spec.space.cost
    )


def infer_schema(spec: RunSpec, data: EvalData) -> TabularSchema | None:
    if isinstance(data.X, Table):
        return TabularSchema.infer(data.X, categorical=spec.categorical, immutable=spec.immutable)
    return None


def validate_envelope(space: ScenarioSpace, envelope: Mapping[str, Any] | None) -> None:
    """Check that the envelope names existing dimensions with well-formed conditions."""
    for name, cond in (envelope or {}).items():
        if name not in space.names:
            raise InvalidRunSpecError(
                f"envelope references unknown dimension {name!r}; dimensions are {space.names}"
            )
        d = space.dim(name)
        if d.kind == "categorical":
            assert d.choices is not None
            vals = list(cond) if isinstance(cond, (list, tuple)) else [cond]
            unknown = [v for v in vals if v not in d.choices]
            if unknown:
                raise InvalidRunSpecError(
                    f"envelope for {name!r} names unknown choice(s) {unknown}; "
                    f"choices are {list(d.choices)}"
                )
            continue
        if not isinstance(cond, (list, tuple)) or len(cond) != 2:
            raise InvalidRunSpecError(f"envelope for {name!r} must be [lo, hi]")
        try:
            lo, hi = float(cond[0]), float(cond[1])
        except (TypeError, ValueError):
            raise InvalidRunSpecError(
                f"envelope for {name!r} must be two numbers [lo, hi], got {list(cond)}"
            ) from None
        if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
            raise InvalidRunSpecError(
                f"envelope for {name!r} must satisfy lo <= hi with finite ends, got {list(cond)}"
            )
        assert d.low is not None and d.high is not None
        tol = 1e-9 * max(1.0, abs(d.low), abs(d.high))
        if lo < d.low - tol or hi > d.high + tol:
            raise InvalidRunSpecError(
                f"envelope for {name!r} is [{lo:g}, {hi:g}], outside the scenario's range "
                f"[{d.low:g}, {d.high:g}]; widen the scenario's params or narrow the envelope"
            )


MAX_CONFIRM_BOOTSTRAP = 1_000_000


def check_confirmation_feasible(spec: RunSpec) -> None:
    """Refuse, before anything runs, a confirmation whose multiplicity correction would need
    an impractical number of bootstrap replicates (a tiny ``alpha`` or a huge family).
    The worst case is ``confirmation_evaluations`` locked scenarios times the gates."""
    cc = spec.confirm
    if cc.correction == "none":
        return
    tests = max(1, spec.budget.confirmation_evaluations) * max(1, len(spec.gates))
    need = min_bootstrap_replicates(tests, cc.alpha, sides=1)
    if need > MAX_CONFIRM_BOOTSTRAP:
        shown = f"{need:,}" if need < 10**12 else f"about {float(need):.2g}"
        raise InvalidRunSpecError(
            f"confirm.alpha = {cc.alpha:g} with up to {tests} holdout tests needs {shown} "
            f"bootstrap replicates per test (limit {MAX_CONFIRM_BOOTSTRAP:,}): raise "
            "confirm.alpha, or lower budget.confirmation_evaluations"
        )


def _in_envelope(
    space: ScenarioSpace, values: Mapping[str, Any], envelope: Mapping[str, Any]
) -> bool:
    for name, cond in envelope.items():
        d = space.dim(name)
        v = values[name]
        if d.kind == "categorical":
            if v not in cond:
                return False
        elif not (float(cond[0]) - 1e-12 <= float(v) <= float(cond[1]) + 1e-12):
            return False
    return True


class _Checkpoint:
    def __init__(self, path: Path | None, header: dict[str, Any] | None = None) -> None:
        self.path = path
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = path.open("w", encoding="utf-8")
            if header is not None:
                self._fh.write(json.dumps(header) + "\n")
                self._fh.flush()

    def write(self, rec: EvaluationRecord) -> None:
        if self.path is not None:
            self._fh.write(json.dumps(rec.to_dict(), default=_json_default) + "\n")
            self._fh.flush()

    def close(self) -> None:
        if self.path is not None:
            self._fh.close()


def _json_default(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


_CKPT_TAG = "__robustera_checkpoint__"


def checkpoint_header(
    spec: RunSpec, adapter: BaseAdapter, search: EvalData, confirm: EvalData | None
) -> dict[str, Any]:
    """Identity of a run: resuming is only allowed when all of this is unchanged."""
    from robustera.core.evaluator import _prediction_hash

    probe = search.X.take(np.arange(min(64, search.n_rows)))
    preds = adapter.run(probe, want_proba=adapter.capabilities.predict_proba)
    return {
        _CKPT_TAG: 1,
        "robustera_version": __version__,  # resume only with the code that wrote it
        "spec_sha256": hashlib.sha256(spec.model_dump_json().encode()).hexdigest(),
        "model_behaviour": _prediction_hash(preds.y_pred, preds.proba),
        "search_fingerprint": search.fingerprint(),
        "confirm_fingerprint": None if confirm is None else confirm.fingerprint(),
    }


def load_checkpoint(
    path: Path, expected_header: dict[str, Any] | None = None
) -> list[EvaluationRecord]:
    """Read a checkpoint; with ``expected_header`` refuse (InvalidRunSpecError) to resume
    a checkpoint written by a different spec, model or data."""
    recs = []
    header: dict[str, Any] | None = None
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if _CKPT_TAG in obj:
                header = obj
                continue
            recs.append(EvaluationRecord.from_dict(obj))
    if expected_header is not None:
        if header is None:
            raise InvalidRunSpecError(f"{path} has no run header; cannot verify it for resume")
        diff = [k for k, v in expected_header.items() if header.get(k) != v]
        if diff:
            raise InvalidRunSpecError(
                f"refusing to resume from {path}: it was written by a different run "
                f"(mismatch in {', '.join(diff)}); delete it or resume with the original "
                "model, data and configuration"
            )
    return recs


def run_stress(
    adapter: BaseAdapter,
    spec: RunSpec,
    search: EvalData,
    confirm: EvalData | None = None,
    *,
    shifts: Mapping[str, EvalData] | None = None,
    checkpoint: str | Path | None = None,
    resume: bool = False,
    progress: ProgressFn | None = None,
) -> RunResult:
    """Execute a full stress-testing run. See module docstring for the procedure."""
    t_start = time.perf_counter()
    started = _now()
    if adapter.capabilities.task != spec.task:
        raise InvalidRunSpecError(
            f"model task {adapter.capabilities.task!r} != run task {spec.task!r}"
        )
    search.name = "search"
    if confirm is not None:
        confirm.name = "confirm"
        if confirm.X.n_rows == search.X.n_rows and confirm.fingerprint() == search.fingerprint():
            raise InvalidRunSpecError("confirmation data must be independent of search data")
        overlap = split_overlap(search, confirm, spec.seed)
        msg = (
            f"an estimated {overlap['leak']:.1%} of confirmation rows (features and label) "
            f"are copies of search rows ({overlap['in_search']:.1%} occur in the search "
            f"data; {overlap['expected']:.1%} duplicate rate expected by chance)"
        )
        # refuse only where duplicates are otherwise rare (so equality means leakage)
        if overlap["leak"] >= 0.5 and overlap["expected"] < 0.05:
            raise InvalidRunSpecError(
                msg + "; confirmation data must be independent of search data"
            )
        if overlap["leak"] > 0.02 + 2 * overlap["leak_se_null"]:
            warnings.warn(
                msg + "; confirmation results are not fully independent",
                RobusteraWarning,
                stacklevel=2,
            )
    else:
        overlap = None
    space = build_space(spec)
    schema = infer_schema(spec, search)
    space.validate_on(search, schema)
    if confirm is not None:
        space.validate_on(confirm, schema)
    validate_envelope(space, spec.envelope)
    metrics = spec.metrics or default_metrics(
        spec.task, search.labelled, adapter.capabilities.predict_proba
    )
    ev = Evaluator(
        adapter,
        spec.gates,
        metrics,
        schema=schema,
        seed=spec.seed,
        n_boot=spec.n_boot,
        level=spec.level,
        block_size=spec.block_size,
        track_memory=spec.track_memory,
    )
    tracker = BudgetTracker(spec.budget)
    if confirm is not None:
        if spec.budget.confirmation_evaluations < 1:
            raise InvalidRunSpecError(
                "confirmation data given but budget.confirmation_evaluations is 0 "
                "(needs >= 1 for the clean baseline, more to confirm failures)"
            )
        check_confirmation_feasible(spec)
        # reserve confirmation predictions up front (fails early, exit 2, if impossible)
        tracker.reserve_predictions(spec.budget.confirmation_evaluations * confirm.n_rows)
    ckpt_path = Path(checkpoint) if checkpoint is not None else None
    header = checkpoint_header(spec, adapter, search, confirm) if ckpt_path is not None else None
    if resume and ckpt_path is not None and ckpt_path.exists():
        splits = {"search": search, **({"confirm": confirm} if confirm is not None else {})}
        ev.preload(load_checkpoint(ckpt_path, header), splits)
        ckpt_path.unlink()
    ckpt = _Checkpoint(ckpt_path, header)
    records: list[EvaluationRecord] = []

    def record(r: EvaluationRecord) -> EvaluationRecord:
        records.append(r)
        ckpt.write(r)
        if progress is not None:
            progress(r)
        return r

    try:
        # ---------------------------------------------------------------- baseline
        clean = ScenarioSpec(steps=(), seed=spec.seed)
        baseline = record(ev.evaluate(clean, search, phase="baseline", tracker=tracker))
        if baseline.status in ("error", "invalid"):
            raise InvalidRunSpecError(f"clean baseline could not be evaluated: {baseline.error}")
        history = History(ndim=space.ndim)
        search_cap = spec.budget.search_evaluations

        def eval_point(u: np.ndarray, phase: str) -> EvaluationRecord | None:
            if tracker.evaluations >= search_cap and phase != "shrink":
                return None
            values = space.decode(u)
            if not space.is_valid(values):
                return None
            scen = space.to_scenario(values, spec.seed)
            r = ev.evaluate(
                scen,
                search,
                phase=phase,
                tracker=tracker,
                values=values,
                u=u,
                severity=space.severity(values),
            )
            if r.status == "skipped":
                return None
            record(r)
            if r.status != "invalid":
                cost = (
                    r.seconds_transform + r.seconds_predict
                    if spec.cost_source == "measured"
                    else scen.estimated_cost(search.n_rows)
                )
                g_hist = r.margin
                if g_hist is None and r.status == "error":
                    g_hist = error_sentinel(history.g)
                history.add(u, g_hist, r.margin_se, cost, r.status)
            return r

        # ---------------------------------------------------------------- sweeps
        sweep_records: dict[str, list[EvaluationRecord]] = {}
        n_sweep = spec.sweep_points * space.ndim
        if spec.sweep_points >= 2 and n_sweep * 3 <= search_cap:
            anchor = space.encode(space.mildest())
            for j, d in enumerate(space.dimensions):
                if d.kind == "categorical":
                    assert d.choices is not None
                    grid = [(i + 0.5) / len(d.choices) for i in range(len(d.choices))]
                else:
                    grid = list(np.linspace(0, 1, spec.sweep_points))
                for x in grid:
                    u = anchor.copy()
                    u[j] = x
                    r = eval_point(space.snap(u), "sweep")
                    if r is not None:
                        sweep_records.setdefault(d.name, []).append(r)

        # ---------------------------------------------------------------- envelope probe
        # the search concentrates on the space's failure boundary, which may lie outside a
        # narrower envelope: the envelope's corners (most severe first) and, if it is
        # smaller than the space, an interior design are always evaluated
        if spec.envelope:
            from robustera.core import envelope as env

            quarter = max(1, search_cap // 4)
            for v in env.corners(space, spec.envelope)[:quarter]:
                eval_point(space.encode(v), "envelope_corner")
            n_in = min(quarter, env.interior_size(space, spec.envelope, search_cap))
            for v in env.interior(space, spec.envelope, n_in, spec.seed):
                eval_point(space.encode(v), "envelope")

        # ---------------------------------------------------------------- search
        method = spec.search.method
        options = dict(spec.search.options)
        if method in ("afbd", "lse"):
            options.setdefault("initial_fraction", spec.budget.initial_fraction)
            options.setdefault("surrogate", spec.surrogate)
        if method == "afbd":
            options.setdefault("exploration_fraction", spec.budget.exploration_fraction)
        search_seed = spec.seed if spec.search.seed is None else spec.search.seed
        searcher = SEARCHERS.get(method)(space, seed=search_seed, **options)
        planned = max(0, search_cap - tracker.evaluations)
        stall = 0
        while tracker.evaluations < search_cap:
            if not tracker.can_evaluate(search.n_rows):
                break
            batch = searcher.propose(history, n=getattr(searcher, "batch_size", 1), total=planned)
            if len(batch) == 0:
                break
            progressed = False
            for u in batch:
                r = eval_point(u, "search")
                if r is not None and not r.cached:
                    progressed = True
                if tracker.evaluations >= search_cap:
                    break
            stall = 0 if progressed else stall + 1
            if stall >= 5:
                searcher.stop_reason = searcher.stop_reason or "no_new_points"
                break
        if tracker.evaluations >= search_cap:  # say why the search ended
            searcher.stop_reason = searcher.stop_reason or "search_budget"
            if tracker.evaluations >= spec.budget.max_evaluations:
                tracker._stop("max_evaluations")

        # ---------------------------------------------------------------- shrink
        shrink_results = []
        if spec.budget.shrink_evaluations > 0 and spec.shrink_targets > 0:
            pre_atlas = build_atlas(
                space, records, seed=spec.seed, alpha=spec.atlas_alpha, surrogate=spec.surrogate
            )
            targets = []
            for reg in sorted(pre_atlas.regions, key=lambda r: r["worst_margin"]):
                lsf = reg["least_severe"]
                if lsf["margin"] is not None:
                    targets.append((space.encode(lsf["values"]), float(lsf["margin"])))
                if len(targets) >= spec.shrink_targets:
                    break
            per = spec.budget.shrink_evaluations // max(1, len(targets)) if targets else 0
            shrink_cap = spec.budget.max_evaluations

            def shrink_eval(u: np.ndarray) -> float | None:
                if tracker.evaluations >= shrink_cap:
                    return None
                r = eval_point(u, "shrink")
                if r is not None and r.margin is None and r.status == "error":
                    return error_sentinel(history.g)
                return None if r is None or r.margin is None else float(r.margin)

            for u0, g0 in targets:
                if per < 1:
                    break
                shrink_results.append(
                    shrink_failure(space, u0, g0, shrink_eval, max_evaluations=per).to_dict()
                )

        # ---------------------------------------------------------------- atlas + curves
        atlas = build_atlas(
            space, records, seed=spec.seed, alpha=spec.atlas_alpha, surrogate=spec.surrogate
        )
        gate_metric = spec.gates[0].metric
        curves: dict[str, Any] = {}
        for name, recs in sweep_records.items():
            d = space.dim(name)
            pts = [
                (
                    r.values[name],
                    r.metrics.get(gate_metric),
                    r.margin_lower,
                    r.margin_upper,
                    r.status,
                )
                for r in recs
            ]
            entry: dict[str, Any] = {
                "dimension": name,
                "source": "observed",
                "metric": gate_metric,
                "points": pts,
                "threshold": spec.gates[0].threshold,
                "direction": spec.gates[0].direction,
            }
            if d.kind != "categorical":
                xs = np.array([p[0] for p in pts], dtype=float)
                ys = np.array([np.nan if p[1] is None else p[1] for p in pts], dtype=float)
                try:
                    assert d.low is not None and d.high is not None
                    entry["stress_auc"] = stress_auc(xs, ys, d.low, d.high)
                    entry["stress_auc_range"] = [d.low, d.high]
                except MetricUnavailable as e:
                    entry["stress_auc"] = None
                    entry["stress_auc_skipped"] = str(e)
            curves[name] = entry
        atlas.curves = curves

        # ---------------------------------------------------------------- confirmation
        confirmation = None
        if confirm is not None:
            confirmation = _confirm(
                spec, space, ev, tracker, records, shrink_results, search, confirm, record
            )

        # ---------------------------------------------------------------- shifts
        shift_results = {}
        for sname, sdata in (shifts or {}).items():
            sdata.name = f"shift:{sname}"
            if not tracker.try_charge_predictions(sdata.n_rows):
                shift_results[sname] = {
                    "status": "skipped",
                    "error": f"max_predictions: {sdata.n_rows} predictions do not fit",
                    "n_rows": sdata.n_rows,
                    "metrics": {},
                }
                continue
            r = ev.evaluate(clean, sdata, phase="natural_shift", tracker=None)
            shift_results[sname] = record(r).to_dict()

        # ---------------------------------------------------------------- subgroups
        # search split: exploratory analysis with corrected tests; subgroups whose
        # search margin is negative are locked and re-tested on the confirmation split
        subgroups: dict[str, Any] = {}
        if search.groups and search.labelled:
            gate0 = spec.gates[0]
            sg_kw: dict[str, Any] = dict(
                threshold=gate0.threshold,
                seed=spec.seed,
                n_boot=spec.confirm.n_boot,
                level=spec.level,
                alpha=spec.confirm.alpha,
                correction=spec.confirm.correction,
            )
            keep_s: dict[str, Any] = {}
            if tracker.try_charge_predictions(search.n_rows):
                ev.evaluate(clean, search, phase="subgroup", tracker=None, keep=keep_s)
            else:
                subgroups["skipped"] = "max_predictions: subgroup analysis does not fit"
            if "ctx" in keep_s:
                subgroups["search"] = subgroup_metrics(
                    gate_metric,
                    keep_s["ctx"],
                    search.groups,
                    spec.min_subgroup_support,
                    clusters=search.clusters,
                    **sg_kw,
                )
                locked_sg = locked_subgroups(subgroups["search"])
                subgroups["locked"] = [list(t) for t in locked_sg]
                if confirm is not None and confirm.groups and locked_sg:
                    keep_c: dict[str, Any] = {}
                    if tracker.try_charge_predictions(confirm.n_rows):
                        ev.evaluate(clean, confirm, phase="subgroup", tracker=None, keep=keep_c)
                    else:
                        subgroups["skipped"] = "max_predictions: subgroup confirmation does not fit"
                    if "ctx" in keep_c:
                        subgroups["confirm"] = subgroup_metrics(
                            gate_metric,
                            keep_c["ctx"],
                            confirm.groups,
                            spec.min_subgroup_support,
                            clusters=confirm.clusters,
                            only=locked_sg,
                            **sg_kw,
                        )

        decision, reasons = _decide(spec, space, baseline, records, confirmation)
    finally:
        ckpt.close()

    manifest = {
        "schema_version": spec.schema_version,
        "robustera_version": __version__,
        "created": started,
        "finished": _now(),
        "run_spec": spec.model_dump(mode="json"),
        "environment": environment_info(),
        "data": {
            "search": {"fingerprint": ev.data_fingerprint(search), "n_rows": search.n_rows},
            **(
                {
                    "confirm": {
                        "fingerprint": ev.data_fingerprint(confirm),
                        "n_rows": confirm.n_rows,
                        "row_overlap_with_search": overlap,
                    }
                }
                if confirm is not None
                else {}
            ),
            **{
                f"shift:{k}": {"fingerprint": v.fingerprint(), "n_rows": v.n_rows}
                for k, v in (shifts or {}).items()
            },
        },
        "model": {
            "adapter": type(adapter).__name__,
            "static_fingerprint": adapter.fingerprint(),
            "behavioural_fingerprint": baseline.prediction_hash,
            "classes": None if adapter.classes_ is None else [str(c) for c in adapter.classes_],
        },
        "schema": None if schema is None else schema.model_dump(mode="json"),
        "space": space.describe(),
        "searcher": {
            "method": spec.search.method,
            "stop_reason": searcher.stop_reason,
            "diagnostics": searcher.diagnostics(),
        },
        "budget": tracker.snapshot(),
        "bootstrap_unit": resampling_unit(search.clusters, spec.block_size),
        "confirmation_lock": None if confirmation is None else confirmation["lock_hash"],
        "confirmation_n_boot": None if confirmation is None else confirmation["n_boot_effective"],
        "evaluation_keys": [[r.split, r.key, r.phase] for r in records],
    }
    return RunResult(
        spec=spec,
        manifest=manifest,
        records=records,
        baseline=baseline,
        atlas=atlas,
        confirmation=confirmation,
        shrink=shrink_results,
        shifts=shift_results,
        subgroups=subgroups,
        decision=decision,
        reasons=reasons,
        seconds=time.perf_counter() - t_start,
    )


def confirmation_pvalue(r: EvaluationRecord, keep: dict[str, Any]) -> tuple[float | None, str]:
    """One-sided p-value for H1: g < 0 on the confirmation split, plus an explanatory note.

    A model error is a failure by itself (p = 0). When the bootstrap is unavailable (too
    few valid replicates, e.g. AUROC on a holdout with almost no positives) no test is
    possible: ``None`` marks the member *untested* (p = 1 in the family), which can make
    the decision ``inconclusive`` but never ``fail``. Shared with
    :mod:`robustera.core.replay`, which recomputes every conclusion from the replay."""
    if r.status == "error":
        return 0.0, "model raised an error on this scenario: " + str(r.error)
    if "gate_bootstraps" in keep:  # several gates: per-gate tests, Bonferroni-combined
        per = {
            name: float(one_sided_pvalue(br.replicates, 0.0, "less"))
            for name, br in keep["gate_bootstraps"].items()
        }
        p = min(1.0, len(per) * min(per.values()))
        detail = ", ".join(f"{k}: {v:.4g}" for k, v in per.items())
        return p, f"per-gate one-sided p ({detail}), Bonferroni over {len(per)} gates"
    if "bootstrap" in keep:
        return float(one_sided_pvalue(keep["bootstrap"].replicates, 0.0, "less")), ""
    return None, "untested: " + (r.error or "bootstrap unavailable")


def lock_hash(keys: list[str]) -> str:
    return hashlib.sha256(json.dumps(keys, sort_keys=True).encode()).hexdigest()


def _first_line(text: str | None, limit: int = 160) -> str:
    line = (text or "").strip().splitlines()[0] if text else ""
    return line if len(line) <= limit else line[: limit - 1] + "…"


def _select_for_confirmation(
    space: ScenarioSpace,
    records: list[EvaluationRecord],
    shrunk: list[dict[str, Any]],
    k: int,
    include_shrunk: bool,
    envelope: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Lock up to ``k`` scenarios using search-split evidence only.

    Candidates are observed failures (``margin < 0`` or a model error). When an envelope is
    declared, its most severe evaluated corners are locked first whether or not they failed
    on the search split, then in-envelope failures (the release decision depends on them);
    within each tier: shrunk failures first, then farthest-point diversity seeded by the
    worst margin (errors count as worst).
    """
    cand = [r for r in records if r.split == "search" and r.u is not None and is_failure(r)]
    uniq: dict[str, EvaluationRecord] = {}
    for r in cand:
        uniq.setdefault(r.key, r)
    cand = list(uniq.values())
    tiers = [cand]
    corner_tier: list[EvaluationRecord] = []
    if envelope:
        from robustera.core.envelope import MAX_LOCKED_CORNERS

        ev_corners = [
            r
            for r in records
            if r.split == "search"
            and getattr(r, "phase", None) == "envelope_corner"
            and r.status not in ("invalid", "skipped")
        ]
        if ev_corners:
            top = max(float(r.severity or 0.0) for r in ev_corners)
            for r in ev_corners:
                if float(r.severity or 0.0) >= top - 1e-9 and r.key not in {
                    x.key for x in corner_tier
                }:
                    corner_tier.append(r)
            corner_tier = corner_tier[:MAX_LOCKED_CORNERS]
        inside = [r for r in cand if _in_envelope(space, r.values, envelope)]
        tiers = [inside, [r for r in cand if r.key not in {x.key for x in inside}]]
    chosen: list[dict[str, Any]] = []
    keys: set[str] = set()

    def worst_key(r: EvaluationRecord) -> float:
        return -np.inf if r.margin is None else float(r.margin)

    def add(r: EvaluationRecord, source: str) -> None:
        chosen.append(
            {
                "values": r.values,
                "key": r.key,
                "source": source,
                "search_margin": r.margin,
                "search_status": r.status,
            }
        )
        keys.add(r.key)

    for r in corner_tier:  # always tested, failing on the search split or not
        if len(chosen) < k:
            add(r, "envelope_corner")
    for tier in tiers:
        if len(chosen) >= k:
            break
        tier_keys = {r.key for r in tier}
        if include_shrunk:
            for s in shrunk:
                if len(chosen) >= k:
                    break
                if s["result_margin"] < 0:
                    rec = next((r for r in tier if r.values == s["result"]), None)
                    if rec is not None and rec.key not in keys and rec.key in tier_keys:
                        add(rec, "shrunk")
        rest = [r for r in tier if r.key not in keys]
        if not rest or len(chosen) >= k:
            continue
        U = np.array([r.u for r in rest], dtype=float)
        sel = [int(np.argmin([worst_key(r) for r in rest]))]
        ref = [np.asarray(space.encode(c["values"])) for c in chosen]
        while len(sel) + len(chosen) < k and len(sel) < len(rest):
            pts = np.vstack([U[sel], *ref]) if ref else U[sel]
            d = np.sqrt(((U[:, None, :] - pts[None, :, :]) ** 2).sum(-1)).min(axis=1)
            d[sel] = -1
            sel.append(int(np.argmax(d)))
        for idx in sel:
            add(rest[idx], "search")
    return chosen[:k]


def _confirm(
    spec: RunSpec,
    space: ScenarioSpace,
    ev: Evaluator,
    tracker: BudgetTracker,
    records: list[EvaluationRecord],
    shrunk: list[dict[str, Any]],
    search: EvalData,
    confirm: EvalData,
    record: Callable[[EvaluationRecord], EvaluationRecord],
) -> dict[str, Any]:
    cc = spec.confirm
    k_max = spec.budget.confirmation_evaluations - 1
    if cc.max_scenarios is not None:
        k_max = min(k_max, cc.max_scenarios)
    locked = _select_for_confirmation(
        space, records, shrunk, max(0, k_max), cc.include_shrunk, spec.envelope
    )
    family_hash = lock_hash([c["key"] for c in locked])
    locked_at = _now()
    # the smallest add-one bootstrap p-value is 1/(B+1): make sure it can survive the
    # multiplicity correction for this family size (recorded as n_boot_effective)
    n_boot = cc.n_boot
    if cc.correction != "none" and locked:
        tests = len(locked) * max(1, len(spec.gates))  # per-gate Bonferroni inside each member
        n_boot = max(n_boot, min_bootstrap_replicates(tests, cc.alpha, sides=1))
    # ---- holdout evaluation happens strictly after the lock
    clean = ScenarioSpec(steps=(), seed=spec.seed)
    keep0: dict[str, Any] = {}
    base = record(
        ev.evaluate(
            clean,
            confirm,
            phase="confirm_baseline",
            tracker=tracker,
            confirmation=True,
            n_boot=n_boot,
            keep=keep0,
        )
    )
    results = []
    pvals = []
    for c in locked:
        scen = space.to_scenario(c["values"], spec.seed)
        keep: dict[str, Any] = {}
        r = record(
            ev.evaluate(
                scen,
                confirm,
                phase="confirm",
                tracker=tracker,
                values=c["values"],
                u=space.encode(c["values"]),
                confirmation=True,
                n_boot=n_boot,
                keep=keep,
                severity=space.severity(c["values"]),
            )
        )
        entry: dict[str, Any] = {
            **c,
            "confirm_key": r.key,
            "status": r.status,
            "margin": r.margin,
            "margin_lower": r.margin_lower,
            "margin_upper": r.margin_upper,
            "metrics": r.metrics,
            "description": r.description,
        }
        entry["p_value"], note = confirmation_pvalue(r, keep)
        if note:
            entry["note"] = note
        # paired degradation relative to the clean holdout (only when rows are preserved)
        if (
            "ctx" in keep
            and "ctx" in keep0
            and scen.label_policy() == "preserves"
            and r.status != "error"
        ):
            try:
                pr = paired_difference(
                    spec.gates[0].metric,
                    keep["ctx"],
                    keep0["ctx"],
                    derive_rng(spec.seed, "paired", r.key),
                    n_boot=n_boot,
                    level=spec.level,
                    clusters=confirm.clusters,
                    block_size=spec.block_size,
                )
                entry["degradation"] = pr.to_dict()
            except (MetricUnavailable, ValueError) as exc:
                entry["degradation"] = {"skipped": str(exc)}
        if r.status == "skipped" or entry["p_value"] is None:
            # the family is fixed at lock time: an untested member stays in it with p = 1
            entry["p_value"] = None
            entry["untested"] = True
            entry["note"] = entry.get("note") or (r.error or "not evaluated")
        results.append(entry)
        pvals.append(1.0 if entry["p_value"] is None else entry["p_value"])
    adj = adjust(pvals, cc.correction) if pvals else np.array([])
    for a, res_entry in zip(adj, results):
        res_entry["p_adjusted"] = None if res_entry.get("untested") else float(a)
        res_entry["confirmed"] = bool(not res_entry.get("untested") and a < cc.alpha)
    return {
        "lock_hash": family_hash,
        "locked_at": locked_at,
        "alpha": cc.alpha,
        "correction": cc.correction,
        "n_boot": cc.n_boot,
        "n_boot_effective": n_boot,
        "family_size": len(results),
        "n_untested": sum(bool(e.get("untested")) for e in results),
        "baseline": {
            "metrics": base.metrics,
            "margin": base.margin,
            "status": base.status,
            "margin_lower": base.margin_lower,
            "margin_upper": base.margin_upper,
        },
        "scenarios": results,
        "n_confirmed": sum(e["confirmed"] for e in results),
        "search_split_rows": search.n_rows,
        "confirm_split_rows": confirm.n_rows,
    }


def _decide(
    spec: RunSpec,
    space: ScenarioSpace,
    baseline: EvaluationRecord,
    records: list[EvaluationRecord],
    confirmation: dict[str, Any] | None,
) -> tuple[str, list[str]]:
    reasons: list[str] = []
    decision = "pass"
    ref_margin: float | None = (
        confirmation["baseline"]["margin"] if confirmation is not None else baseline.margin
    )
    split = "confirmation" if confirmation is not None else "search"
    if ref_margin is None:
        return "invalid", [f"clean {split} baseline has no gate margin"]
    if ref_margin < 0:
        decision = "fail"
        reasons.append(f"clean model fails the gate on the {split} split (margin {ref_margin:.4g})")
    if spec.envelope:
        in_env = [
            r
            for r in records
            if r.split == "search"
            and r.u is not None
            and _in_envelope(space, r.values, spec.envelope)
        ]
        errors = [r for r in in_env if r.status == "error"]
        if errors:
            # a crash is a failure by itself: no statistics needed
            decision = "fail"
            reasons.append(
                f"model raised errors on {len(errors)} search scenario(s) inside the declared "
                f"operating envelope (e.g. {errors[0].description}: "
                f"{_first_line(errors[0].error)})"
            )
        if confirmation is not None:
            bad = [
                e
                for e in confirmation["scenarios"]
                if e["confirmed"] and _in_envelope(space, e["values"], spec.envelope)
            ]
            if bad:
                decision = "fail"
                reasons.append(
                    f"{len(bad)} confirmed failure(s) inside the declared operating envelope"
                )
            locked = {e["key"] for e in confirmation["scenarios"] if not e.get("untested")}
            untested = {r.key for r in in_env if is_failure(r) and r.status != "error"} - locked
            if untested and decision == "pass":
                decision = "inconclusive"
                reasons.append(
                    f"{len(untested)} observed in-envelope failure(s) could not be confirmed "
                    "within the confirmation budget (raise confirmation_evaluations)"
                )
        else:
            bad_s = [r for r in in_env if r.status == "fail"]
            if bad_s:
                decision = "fail"
                reasons.append(
                    f"{len(bad_s)} significant search failure(s) (no confirmation data) inside "
                    "the declared operating envelope"
                )
        # the envelope must actually have been examined
        corner_recs = [
            r
            for r in records
            if r.split == "search"
            and r.phase == "envelope_corner"
            and r.status not in ("invalid", "skipped")
        ]
        if not corner_recs and decision == "pass":
            decision = "inconclusive"
            reasons.append(
                "the envelope's corners could not be evaluated within the search budget, so "
                "the envelope was not examined (raise the budget)"
            )
        if confirmation is not None and corner_recs and decision == "pass":
            c_entries = [
                e for e in confirmation["scenarios"] if e.get("source") == "envelope_corner"
            ]
            if not c_entries or any(e.get("untested") for e in c_entries):
                decision = "inconclusive"
                reasons.append(
                    "the envelope's most severe corner was not tested on the holdout "
                    "(raise confirmation_evaluations)"
                )
    if decision == "pass":
        n_err = sum(r.status == "error" for r in records if r.split == "search")
        n_conf = (
            0
            if confirmation is None
            else sum(bool(e.get("confirmed")) for e in confirmation["scenarios"])
        )
        if not spec.envelope and (n_conf or n_err):
            found = []
            if n_conf:
                found.append(f"{n_conf} failure(s) confirmed on the holdout")
            if n_err:
                found.append(f"model errors on {n_err} scenario(s)")
            reasons.append(
                "pass only because no operating envelope was declared: "
                + " and ".join(found)
                + " do not block release. Declare envelope= for the conditions the model "
                "must handle to make them release-blocking"
            )
        elif not spec.envelope:
            reasons.append("all release gates passed (no envelope declared)")
        else:
            n_obs_in = sum(
                1
                for r in records
                if r.split == "search"
                and r.u is not None
                and is_failure(r)
                and _in_envelope(space, r.values, spec.envelope)
            )
            reasons.append(
                "all release gates passed inside the declared operating envelope (no failure "
                "there was confirmed on the holdout"
                + (
                    f"; {n_obs_in} search-split failure(s) inside it were not confirmed"
                    if n_obs_in and confirmation is not None
                    else ""
                )
                + ")"
                + (
                    f"; {n_conf} failure(s) confirmed outside it are reported, not release-blocking"
                    if n_conf
                    else ""
                )
            )
    return decision, reasons
