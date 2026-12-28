"""Deterministic replay of a recorded run from its versioned manifest.

Replay

1. re-evaluates every recorded scenario with the recorded seeds, schema and bootstrap
   settings, and compares status, margins, CIs, metrics and prediction hashes;
2. checks the data fingerprints and the model's behavioural fingerprint;
3. **recomputes the conclusions** from the replayed evaluations — the confirmation lock
   hash, every confirmation p-value, the multiplicity adjustment, the ``confirmed`` flags
   and the release decision — and compares them with the recorded report.

``ok`` requires every recorded split to be supplied, every evaluation to match, every
fingerprint to match and every conclusion to match. Exact equality is expected on the same
platform and library versions. Replay does not re-run the searcher itself; it verifies the
recorded evaluations and everything concluded from them.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from robustera.adapters.base import BaseAdapter
from robustera.core.data import EvalData, TabularSchema
from robustera.core.errors import ReplayMismatchError
from robustera.core.evaluator import EvaluationRecord, Evaluator
from robustera.core.runspec import SCHEMA_VERSION, RunSpec
from robustera.metrics.registry import default_metrics
from robustera.scenarios.spec import ScenarioSpec


def _as_eval(d: EvalData | tuple[Any, Any]) -> EvalData:
    if isinstance(d, EvalData):
        return d
    X, y = d
    return EvalData.build(X, y)


# phases in which the runner never records a budget-skipped evaluation
_NEVER_SKIPPED = frozenset(
    {"baseline", "sweep", "envelope_corner", "envelope", "search", "confirm_baseline"}
)


@dataclass
class ReplayReport:
    n_checked: int = 0
    n_matched: int = 0
    mismatches: list[dict[str, Any]] = field(default_factory=list)
    fingerprints: dict[str, bool] = field(default_factory=dict)

    missing_splits: list[str] = field(default_factory=list)
    conclusion_mismatches: list[dict[str, Any]] = field(default_factory=list)
    conclusions_verified: bool = False

    @property
    def ok(self) -> bool:
        return (
            self.n_checked > 0
            and not self.mismatches
            and all(self.fingerprints.values())
            and not self.missing_splits
            and not self.conclusion_mismatches
            and self.conclusions_verified
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "n_checked": self.n_checked,
            "n_matched": self.n_matched,
            "mismatches": self.mismatches,
            "fingerprints": self.fingerprints,
            "missing_splits": self.missing_splits,
            "conclusions_verified": self.conclusions_verified,
            "conclusion_mismatches": self.conclusion_mismatches,
        }


def _load_report(path: str | Path) -> dict[str, Any] | None:
    p = Path(path)
    if p.is_dir():
        p = p / "report.json"
    if p.name != "report.json" or not p.exists():
        return None
    doc: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
    return doc


def load_bundle(path: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load ``(manifest, records)`` from a bundle directory, ``report.json`` or
    ``manifest.json`` (records are then read from the sibling ``records.jsonl``)."""
    p = Path(path)
    if p.is_dir():
        p = p / "report.json" if (p / "report.json").exists() else p / "manifest.json"
    doc = json.loads(p.read_text(encoding="utf-8"))
    if "manifest" in doc and "records" in doc:
        manifest, records = doc["manifest"], doc["records"]
    else:
        manifest = doc
        rec_path = p.parent / "records.jsonl"
        if not rec_path.exists():
            raise ReplayMismatchError(f"records.jsonl not found next to {p}")
        records = [
            json.loads(line)
            for line in rec_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    major = str(manifest.get("schema_version", "0")).split(".")[0]
    if major != SCHEMA_VERSION.split(".")[0]:
        raise ReplayMismatchError(
            f"manifest schema {manifest.get('schema_version')} is incompatible with "
            f"{SCHEMA_VERSION}"
        )
    return manifest, records


def _close(a: Any, b: Any, tol: float) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)
    return bool(a == b)


def _copy_mismatches(bundle: str | Path) -> list[dict[str, Any]]:
    """A saved run folder holds the records and the manifest twice: inside ``report.json``
    and as ``records.jsonl`` / ``manifest.json``. Replay verifies the ``report.json`` copy,
    so the sibling files must be identical to it, or an edited copy would go unnoticed."""
    p = Path(bundle)
    if p.is_dir():
        p = p / "report.json"
    if p.name != "report.json" or not p.exists():
        return []
    doc = json.loads(p.read_text(encoding="utf-8"))
    if "records" not in doc or "manifest" not in doc:
        return []
    out: list[dict[str, Any]] = []
    rec_path = p.parent / "records.jsonl"
    if rec_path.exists():
        lines = rec_path.read_text(encoding="utf-8").splitlines()
        sib = [json.loads(line) for line in lines if line.strip()]
        if sib != doc["records"]:
            first = next(
                (i for i, (a, b) in enumerate(zip(sib, doc["records"])) if a != b),
                min(len(sib), len(doc["records"])),
            )
            out.append(
                {
                    "index": first,
                    "phase": "bundle",
                    "description": "records.jsonl differs from the records in report.json",
                    "diffs": {"records.jsonl": len(sib), "report.json": len(doc["records"])},
                }
            )
    man_path = p.parent / "manifest.json"
    if man_path.exists() and json.loads(man_path.read_text(encoding="utf-8")) != doc["manifest"]:
        out.append(
            {
                "index": None,
                "phase": "bundle",
                "description": "manifest.json differs from the manifest in report.json",
                "diffs": {},
            }
        )
    return out


def replay(
    bundle: str | Path,
    model: Any,
    search: EvalData | tuple[Any, Any],
    confirm: EvalData | tuple[Any, Any] | None = None,
    *,
    shifts: Mapping[str, EvalData | tuple[Any, Any]] | None = None,
    tolerance: float = 1e-9,
    strict: bool = False,
) -> ReplayReport:
    """Re-evaluate all recorded evaluations; ``strict`` raises on any mismatch.

    ``model`` may be an adapter or any supported model (wrapped with the recorded task);
    data may be :class:`EvalData` or ``(X, y)`` tuples, built exactly as in the run.
    """
    manifest, records = load_bundle(bundle)
    spec = RunSpec.model_validate(manifest["run_spec"])
    if not isinstance(model, BaseAdapter):
        from robustera.adapters import wrap_model

        model = wrap_model(model, task=spec.task)
    search = _as_eval(search)
    confirm = None if confirm is None else _as_eval(confirm)
    shifts = {k: _as_eval(v) for k, v in (shifts or {}).items()}
    schema = TabularSchema.model_validate(manifest["schema"]) if manifest.get("schema") else None
    search.name = "search"
    splits: dict[str, EvalData] = {"search": search}
    if confirm is not None:
        confirm.name = "confirm"
        splits["confirm"] = confirm
    for k, v in (shifts or {}).items():
        v.name = f"shift:{k}"
        splits[v.name] = v
    report = ReplayReport()
    for name, d in splits.items():
        rec = manifest["data"].get(name)
        if rec is not None:
            report.fingerprints[f"data:{name}"] = rec["fingerprint"] == d.fingerprint()
    metrics = spec.metrics or default_metrics(
        spec.task, search.labelled, model.capabilities.predict_proba
    )
    ev = Evaluator(
        model,
        list(spec.gates),
        metrics,
        schema=schema,
        seed=spec.seed,
        n_boot=spec.n_boot,
        level=spec.level,
        block_size=spec.block_size,
    )
    confirm_boot = int(manifest.get("confirmation_n_boot") or spec.confirm.n_boot)
    needed = {r["split"] for r in records if r["status"] != "skipped"}
    report.missing_splits = sorted(needed - set(splits))
    # structural checks: the record list must be the one the manifest
    # lists, and a "skipped" record is only legitimate where a budget cap was recorded
    keys = [[r["split"], r["key"], r["phase"]] for r in records]
    if keys != manifest.get("evaluation_keys"):
        report.mismatches.append(
            {
                "index": None,
                "phase": "bundle",
                "description": "evaluation_keys",
                "diffs": {
                    "records": len(keys),
                    "manifest": len(manifest.get("evaluation_keys") or []),
                },
            }
        )
    report.mismatches.extend(_copy_mismatches(bundle))
    stop = (manifest.get("budget") or {}).get("stop_reason")
    replayed: list[EvaluationRecord] = []
    keeps: dict[str, dict[str, Any]] = {}
    for r in records:
        if r["status"] == "skipped":
            if r["phase"] in _NEVER_SKIPPED or not stop:
                report.mismatches.append(
                    {
                        "index": r["index"],
                        "phase": r["phase"],
                        "description": r["description"],
                        "diffs": {
                            "status": {
                                "recorded": "skipped",
                                "replayed": "a skip needs a recorded budget stop",
                            }
                        },
                    }
                )
            continue
        if r["split"] not in splits:
            continue
        scen = ScenarioSpec.model_validate(r["scenario"])
        n_boot = confirm_boot if r["phase"].startswith("confirm") else spec.n_boot
        keep: dict[str, Any] | None = {} if r["phase"] == "confirm" else None
        new = ev.evaluate(
            scen,
            splits[r["split"]],
            phase=r["phase"],
            n_boot=n_boot,
            values=r.get("values"),
            u=None if r.get("u") is None else np.asarray(r["u"], dtype=float),
            severity=r.get("severity"),
            keep=keep,
        )
        replayed.append(new)
        if keep is not None:
            keeps[new.key] = keep
        report.n_checked += 1
        diffs = {}
        for k in ("status", "margin", "margin_lower", "margin_upper", "prediction_hash"):
            if not _close(r.get(k), getattr(new, k), tolerance):
                diffs[k] = {"recorded": r.get(k), "replayed": getattr(new, k)}
        for m, v in r["metrics"].items():
            if not _close(v, new.metrics.get(m), tolerance):
                diffs[f"metrics.{m}"] = {"recorded": v, "replayed": new.metrics.get(m)}
        if r["phase"] == "baseline":
            report.fingerprints["model:behavioural"] = (
                manifest["model"]["behavioural_fingerprint"] == new.prediction_hash
            )
        if diffs:
            report.mismatches.append(
                {
                    "index": r["index"],
                    "phase": r["phase"],
                    "description": r["description"],
                    "diffs": diffs,
                }
            )
        else:
            report.n_matched += 1
    doc = _load_report(bundle)
    if doc is not None and not report.missing_splits:
        _verify_conclusions(doc, spec, replayed, keeps, report, tolerance)
    if strict and not report.ok:
        raise ReplayMismatchError(json.dumps(report.to_dict(), indent=2, default=str)[:4000])
    return report


def _verify_conclusions(
    doc: dict[str, Any],
    spec: RunSpec,
    replayed: list[EvaluationRecord],
    keeps: dict[str, dict[str, Any]],
    report: ReplayReport,
    tolerance: float,
) -> None:
    """Recompute lock hash, p-values, adjustment, confirmed flags and decision."""
    from robustera.core.runner import (
        _decide,
        _select_for_confirmation,
        build_space,
        confirmation_pvalue,
        lock_hash,
    )
    from robustera.stats.multiplicity import adjust

    def mismatch(what: str, recorded: Any, recomputed: Any) -> None:
        report.conclusion_mismatches.append(
            {"what": what, "recorded": recorded, "recomputed": recomputed}
        )

    space = build_space(spec)
    conf = doc.get("confirmation")
    new_conf: dict[str, Any] | None = None
    if conf is not None:
        entries = conf.get("scenarios", [])
        h = lock_hash([e["key"] for e in entries])
        if h != conf.get("lock_hash"):
            mismatch("confirmation.lock_hash", conf.get("lock_hash"), h)
        # the family itself must follow from the replayed search evidence
        k_max = spec.budget.confirmation_evaluations - 1
        if spec.confirm.max_scenarios is not None:
            k_max = min(k_max, spec.confirm.max_scenarios)
        family = _select_for_confirmation(
            space,
            replayed,
            doc.get("shrink") or [],
            max(0, k_max),
            spec.confirm.include_shrunk,
            spec.envelope,
        )
        if [c["key"] for c in family] != [e["key"] for e in entries]:
            mismatch(
                "confirmation.family",
                [e.get("description", e["key"]) for e in entries],
                [c["key"] for c in family],
            )
        by_key = {r.key: r for r in replayed if r.phase == "confirm"}
        pvals: list[float] = []
        new_entries = []
        for e in entries:
            rec = by_key.get(e.get("confirm_key", ""))
            p: float | None = None
            if rec is not None:
                p, _ = confirmation_pvalue(rec, keeps.get(rec.key, {}))
            untested = p is None
            pvals.append(1.0 if p is None else p)
            if not _close(e.get("p_value"), p, max(tolerance, 1e-12)):
                mismatch(f"p_value[{e.get('description')}]", e.get("p_value"), p)
            new_entries.append({**e, "untested": untested})
        adj: Any = adjust(pvals, conf.get("correction", "holm")) if pvals else []
        alpha = float(conf.get("alpha", spec.confirm.alpha))
        for e, a in zip(new_entries, adj):
            confirmed = bool(not e["untested"] and a < alpha)
            if bool(e.get("confirmed")) != confirmed:
                mismatch(f"confirmed[{e.get('description')}]", e.get("confirmed"), confirmed)
            e["confirmed"] = confirmed
        base = next((r for r in replayed if r.phase == "confirm_baseline"), None)
        new_conf = {
            "scenarios": new_entries,
            "baseline": {"margin": None if base is None else base.margin},
        }
    baseline = next((r for r in replayed if r.phase == "baseline"), None)
    if baseline is None:
        mismatch("baseline", "present", "missing")
        return
    decision, _ = _decide(spec, space, baseline, replayed, new_conf)
    if decision != doc.get("decision"):
        mismatch("decision", doc.get("decision"), decision)
    report.conclusions_verified = True
