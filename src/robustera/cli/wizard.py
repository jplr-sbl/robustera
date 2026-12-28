"""``robustera init``: an interactive wizard that writes a ready-to-run YAML config.

The wizard only *writes a config*. The file it produces is an ordinary config, validated
with the same schema as a hand-written one, so running it gives exactly the same result as
the equivalent hand-written file. Questions are asked with ``typer.prompt``; every answer
is checked as it is given, and a bad answer is asked again.

The parts are kept separate for testing: :class:`Answers` holds the choices, and
:func:`config_text` turns them into commented YAML without any prompting.
"""

from __future__ import annotations

import csv
import hashlib
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import typer
import yaml

from robustera.cli.config import ALLOWED_ESTIMATORS, SKLEARN_DATASETS

# Scenario menu: (key, operator, parameter, unit, description, search upper, envelope upper)
SCENARIOS: list[tuple[str, str, str, str, str, float, float]] = [
    ("missing", "mcar", "rate", "fraction of values", "values go missing at random", 0.5, 0.1),
    ("noise", "gaussian_noise", "scale", "standard deviations", "measurement noise", 1.0, 0.25),
    ("drift", "affine_shift", "shift", "standard deviations", "values drift (offset)", 1.0, 0.25),
    (
        "outage",
        "feature_dropout",
        "fraction",
        "fraction of features",
        "whole features go missing",
        0.5,
        0.1,
    ),
]
METRICS = {
    "classification": ["accuracy", "balanced_accuracy", "f1_macro"],
    "regression": ["rmse", "mae", "r2"],
}
BUDGETS = {  # preset: (max_evaluations, confirmation_evaluations)
    "quick": (30, 6),
    "standard": (60, 10),
    "thorough": (150, 20),
}
# models that need imputation (and, for some, scaling) before they can see missing values
_NATIVE_NAN = ("HistGradientBoostingClassifier", "HistGradientBoostingRegressor")
_NEEDS_SCALING = (
    "LogisticRegression",
    "RidgeClassifier",
    "Ridge",
    "LinearRegression",
    "SVC",
    "SVR",
    "KNeighborsClassifier",
    "KNeighborsRegressor",
    "MLPClassifier",
    "MLPRegressor",
)


@dataclass
class ScenarioChoice:
    key: str
    operator: str
    param: str
    search_hi: float
    envelope_hi: float
    features: list[str] | None = None


@dataclass
class Answers:
    """Everything the wizard asks. Paths are written as given (relative to the config)."""

    source: dict[str, Any]
    task: str
    model: dict[str, Any]
    split: dict[str, float]
    metric: str
    threshold: float
    scenarios: list[ScenarioChoice]
    budget: str = "standard"
    seed: int = 0
    output: str = "robustera_runs/run"
    notes: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- YAML
# characters that end a YAML comment line (PyYAML also treats NEL, LS and PS as breaks) or
# that a terminal would interpret: data-derived text must never contain them raw
_BREAKS = {"\n", "\r", "\x85", "\u2028", "\u2029"}


def _unsafe(c: str) -> bool:
    import unicodedata

    from yaml.reader import Reader

    return (
        c in _BREAKS
        or unicodedata.category(c) in ("Cc", "Cf", "Cs", "Co", "Cn")  # controls, format, ...
        or bool(Reader.NON_PRINTABLE.match(c))  # characters PyYAML refuses to read
    )


def safe_text(s: str) -> str:
    """Text from the data (column names) made safe for a YAML comment or a terminal line:
    every control, format, line-break or YAML-unreadable character is shown as an escape,
    e.g. ``\\n`` or ``\\x9b``."""
    return "".join(c.encode("unicode_escape").decode("ascii") if _unsafe(c) else c for c in str(s))


def _flow(v: Any) -> str:
    """One-line YAML for a value (lists and mappings in flow style)."""
    out = yaml.safe_dump(v, default_flow_style=True, sort_keys=False, width=1000).strip()
    # a bare scalar is dumped as a document with an explicit end marker ("0.5\n...")
    return out.removesuffix("...").strip()


def config_text(a: Answers) -> str:
    """Commented YAML config for the answers. Pure: no prompting, no file access."""
    max_ev, conf_ev = BUDGETS[a.budget]
    L: list[str] = [
        "# Robustera run config, written by `robustera init`.",
        "# Check it:  robustera validate THIS_FILE",
        "# Run it:    robustera run THIS_FILE",
        "# Every field is documented in docs/configuration.md. Edit freely.",
    ]
    L += [f"# Note: {safe_text(n)}" for n in a.notes]  # never let data text become YAML
    L += [
        "",
        f"task: {a.task}",
        "",
        "data:",
        f"  source: {_flow(a.source)}",
        "  # train: rows used to fit the model; search: rows the stress test explores;",
        "  # confirm: an independent holdout that double-checks every failure.",
        f"  split: {_flow(a.split)}",
        "",
        "model:",
    ]
    for k, v in a.model.items():
        L.append(f"  {k}: {_flow(v)}")
    L += [
        "",
        "# The quality bar: the run fails if the model drops past it inside the envelope.",
        f"gates: [{{metric: {a.metric}, threshold: {_flow(a.threshold)}}}]",
        "",
        "# What to try. Each range is explored; the search concentrates near the boundary.",
        "scenarios:" if a.scenarios else "scenarios: []",
    ]
    env: dict[str, list[float]] = {}
    for c in a.scenarios:
        step: dict[str, Any] = {
            "operator": c.operator,
            "name": c.key,
            "params": {c.param: [0.0, c.search_hi]},
        }
        if c.features:
            step["config"] = {"features": c.features}
        L.append(f"  - {_flow(step)}")
        env[f"{c.key}.{c.param}"] = [0.0, c.envelope_hi]
    L += [
        "",
        "# The conditions the model MUST handle. A failure confirmed inside this envelope fails",
        "# the run (exit code 1); failures beyond it are mapped and reported, not blocking.",
        f"envelope: {_flow(env)}",
        "",
        f"# Budget preset: {a.budget}. max_evaluations: scenario evaluations on the search",
        "# data; confirmation_evaluations: holdout tests reserved up front.",
        f"budget: {{max_evaluations: {max_ev}, confirmation_evaluations: {conf_ev}}}",
        "",
        f"seed: {a.seed}",
        f"output: {_flow(a.output)}",
        "reports: [html, json, csv]",
        "",
    ]
    return "\n".join(L)


# --------------------------------------------------------------------------- data helpers
def _csv_columns(path: Path) -> list[str]:
    with path.open(newline="", encoding="utf-8") as fh:
        header = next(csv.reader(fh), None)
    if not header:
        raise typer.BadParameter(f"{path} has no header row")
    return header


def _parquet_columns(path: Path) -> list[str]:
    try:
        import pyarrow.parquet as pq
    except ImportError as e:  # pragma: no cover - optional dependency
        raise typer.BadParameter("parquet needs `pip install robustera[parquet]`") from e
    return list(pq.read_schema(path).names)


def suggest_task(y: np.ndarray) -> str:
    """classification for text labels or few integer-valued labels, else regression."""
    y = np.asarray(y)
    if y.dtype.kind not in "fiu":
        return "classification"
    vals = y[np.isfinite(y.astype(float))].astype(float)
    if vals.size and np.all(np.mod(vals, 1) == 0) and np.unique(vals).size <= 20:
        return "classification"
    return "regression"


def _non_numeric(cols: dict[str, np.ndarray]) -> list[str]:
    return [k for k, v in cols.items() if np.asarray(v).dtype.kind not in "fiub"]


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel(path: Path, config_dir: Path) -> str:
    try:
        return os.path.relpath(path.resolve(), config_dir.resolve())
    except ValueError:  # different drive on Windows
        return str(path.resolve())


def suggest_threshold(score: float, metric: str) -> float:
    """A starting point only: 0.05 below a higher-is-better clean score (floored to 0.01),
    or 20% above a lower-is-better one. The user decides the real bar."""
    from robustera.metrics.registry import get_metric

    if get_metric(metric).direction == "higher":
        # round first: (0.95 - 0.05) * 100 is 89.99999999999999 in floating point
        return max(0.0, math.floor(round((score - 0.05) * 100, 6)) / 100)
    return float(f"{score * 1.2:.3g}")


def clean_score(text: str, base: Path, metric: str) -> float:
    """Train the model as the config text says and score it on the clean search split.

    ``text`` is parsed with ``yaml.safe_load`` and the same schema as a config file, in
    memory: no temporary file. Relative paths resolve against ``base``. The model is
    built without ``trust_model`` or ``allow_import``, so no pickle or import can run."""
    from robustera.adapters import wrap_model
    from robustera.cli.config import RunConfig, build_model, load_data, to_eval
    from robustera.metrics.registry import MetricContext, get_metric

    cfg = RunConfig.model_validate(yaml.safe_load(text))
    splits = load_data(cfg, base)
    assert cfg.model is not None
    adapter = wrap_model(build_model(cfg.model, base, splits.get("train")), task=cfg.task)
    data = to_eval(splits["search"], "search", None)
    m = get_metric(metric)
    want = bool(m.needs_proba and adapter.capabilities.predict_proba)
    preds = adapter.run(data.X, want_proba=want)  # the evaluator's own prediction path
    ctx = MetricContext(  # built exactly as Evaluator._context builds it
        task=adapter.capabilities.task,
        y=data.y,
        y_pred=preds.y_pred,
        proba=preds.proba,
        classes=adapter.classes_,
    )
    return float(m.fn(ctx))


# --------------------------------------------------------------------------- prompting

LABEL_NAMES = ("label", "target", "y", "class", "outcome")


def _guess_label(cols: list[str]) -> str | None:
    """A suggested label column: a conventionally named one, else None (no default)."""
    by_lower = {c.lower(): c for c in cols}
    return next((by_lower[n] for n in LABEL_NAMES if n in by_lower), None)


def _say(text: str = "", **style: Any) -> None:
    colour = bool(style) and not os.environ.get("NO_COLOR")
    typer.echo(typer.style(text, **style) if colour else text)


def _choose(question: str, options: list[str], default: str) -> str:
    for i, o in enumerate(options, 1):
        _say(f"    {i}) {o}")
    while True:
        ans = str(typer.prompt(question, default=default)).strip()
        if ans.isdigit() and 1 <= int(ans) <= len(options):
            return options[int(ans) - 1]
        if ans in options:
            return ans
        _say(f"    Please answer with a number 1-{len(options)} or one of the names.", fg="red")


def _float(
    question: str, default: float | None, lo: float | None = None, hi: float | None = None
) -> float:
    while True:
        raw = typer.prompt(question, default=None if default is None else _flow(default))
        try:
            v = float(raw)
        except (TypeError, ValueError):
            _say("    Please enter a number.", fg="red")
            continue
        if not math.isfinite(v) or (lo is not None and v < lo) or (hi is not None and v > hi):
            rng = f"between {lo} and {hi}" if hi is not None else f"at least {lo}"
            _say(f"    Please enter a number {rng}.", fg="red")
            continue
        return v


def _path(question: str, suffixes: tuple[str, ...]) -> Path:
    while True:
        p = Path(str(typer.prompt(question)).strip().strip("'\"")).expanduser()
        if not p.is_file():
            _say(f"    File not found: {p}", fg="red")
            continue
        if suffixes and p.suffix.lower() not in suffixes:
            _say(f"    Expected a {' or '.join(suffixes)} file.", fg="red")
            continue
        return p


def ask(config_path: Path) -> Answers:
    """Ask the questions. Returns the answers; writes nothing."""
    from robustera.cli.config import SourceConfig, load_source

    cdir = config_path.resolve().parent
    notes: list[str] = []
    _say("Robustera setup: a few questions, then a ready-to-run config.", bold=True)
    _say("Press Enter to accept the [default]. Ctrl-C quits without writing anything.\n")

    # ---- 1. data
    _say("1. Your data", bold=True)
    kind = _choose("Data source", ["csv", "parquet", "npz", "sklearn sample dataset"], "1")
    source: dict[str, Any]
    if kind == "sklearn sample dataset":
        name = _choose("Which dataset", list(SKLEARN_DATASETS), "1")
        source = {"type": "sklearn", "name": name}
        X, y, names = load_source(SourceConfig(**source), cdir)
    elif kind == "npz":
        p = _path("Path to the .npz file (arrays X and y)", (".npz",))
        source = {"type": "npz", "path": _rel(p, cdir)}
        X, y, names = load_source(SourceConfig(**source), cdir)
        names = names or [f"x{i}" for i in range(np.asarray(X).shape[1])]
    else:
        p = _path(f"Path to the .{kind} file", (".csv",) if kind == "csv" else (".parquet", ".pq"))
        cols = _csv_columns(p) if kind == "csv" else _parquet_columns(p)
        _say(f"    Columns: {', '.join(safe_text(c) for c in cols)}")
        guess = _guess_label(cols)
        while True:
            target = str(
                typer.prompt("Which column is the label (what the model predicts)?", default=guess)
            ).strip()
            if target in cols:
                break
            _say("    That is not one of the columns above.", fg="red")
        source = {"type": kind, "path": _rel(p, cdir), "target": target}
        X, y, names = load_source(SourceConfig(**source), cdir)
        text_cols = _non_numeric(X) if isinstance(X, dict) else []
        if text_cols:
            _say(
                f"    These columns are text, and the built-in models need numbers: "
                f"{', '.join(safe_text(c) for c in text_cols)}"
            )
            if typer.confirm("    Leave them out of the features?", default=True):
                names = [n for n in (names or []) if n not in text_cols]
                source["features"] = names
                notes.append(f"text columns left out of the features: {', '.join(text_cols)}")
    n_rows = len(y)
    _say(f"    {n_rows} rows, {len(names or [])} features.")

    # ---- 2. task
    _say("\n2. The task", bold=True)
    task = _choose(
        "Task",
        ["classification", "regression"],
        "1" if suggest_task(np.asarray(y)) == "classification" else "2",
    )

    # ---- 3. model
    _say("\n3. The model", bold=True)
    how = _choose(
        "How should Robustera get the model?",
        ["train one from your data", "load a saved model file (pickle)"],
        "1",
    )
    model: dict[str, Any]
    if how.startswith("train"):
        allowed = [
            e
            for e in ALLOWED_ESTIMATORS
            if e.endswith("Regressor" if task == "regression" else "Classifier")
            or e
            in (
                {"LinearRegression", "Ridge", "SVR"}
                if task == "regression"
                else {"LogisticRegression", "RidgeClassifier", "SVC", "GaussianNB"}
            )
        ]
        default_est = (
            "HistGradientBoostingRegressor"
            if task == "regression"
            else "HistGradientBoostingClassifier"
        )
        est = _choose("Model type", allowed, str(allowed.index(default_est) + 1))
        model = {"estimator": est}
        if est.startswith(
            ("RandomForest", "ExtraTrees", "GradientBoosting", "HistGradient", "DecisionTree")
        ):
            model["params"] = {"random_state": 0}
        if est not in _NATIVE_NAN:
            steps = ["SimpleImputer"] + (["StandardScaler"] if est in _NEEDS_SCALING else [])
            _say(f"    {est} cannot take missing values directly; the stress test creates them.")
            if typer.confirm(f"    Add preprocessing {steps}?", default=True):
                model["preprocess"] = steps
        split = {"train": 0.4, "search": 0.3, "confirm": 0.3, "seed": 0}
    else:
        p = _path("Path to the model file", ())
        model = {"pickle": _rel(p, cdir), "sha256": sha256_of(p)}
        _say("    Loading a pickle can run code from the file. Robustera pins its SHA-256 and")
        _say("    will only load it when you pass --trust-model to run or validate.")
        notes.append("the model is a pickle file: run with --trust-model, only if you trust it")
        split = {"train": 0.0, "search": 0.5, "confirm": 0.5, "seed": 0}

    # ---- 4. quality bar
    _say("\n4. The quality bar", bold=True)
    metric = _choose("Metric", METRICS[task], "1")
    from robustera.metrics.registry import get_metric

    higher = get_metric(metric).direction == "higher"
    default_thr: float | None = None
    if "estimator" in model and typer.confirm(
        "    Train the model now and measure its clean score, to help choose? "
        "(takes a few seconds)",
        default=True,
    ):
        probe = Answers(
            source=source,
            task=task,
            model=model,
            split=split,
            metric=metric,
            threshold=0.0,
            scenarios=[],
            output="robustera_runs/_probe",
        )
        try:
            score = clean_score(config_text(probe), cdir, metric)
            default_thr = suggest_threshold(score, metric)
            _say(f"    Clean {metric} on the search data: {score:.4g}")
        except Exception as e:  # measuring is optional; never block the wizard
            first = (str(e).strip().splitlines() or [""])[0]
            _say(f"    Could not measure it ({type(e).__name__}: {safe_text(first)}).", fg="yellow")
    word = "at least" if higher else "at most"
    threshold = _float(f"The model must keep {metric} {word}", default_thr)

    # ---- 5. scenarios
    _say("\n5. What should the model survive?", bold=True)
    for i, (key, _op, _par, unit, desc, *_rest) in enumerate(SCENARIOS, 1):
        _say(f"    {i}) {key}: {desc} ({unit})")
    while True:
        raw = str(typer.prompt("Pick one or more, comma-separated", default="1,2"))
        try:
            idx = sorted({int(x) for x in raw.replace(" ", "").split(",") if x})
        except ValueError:
            idx = []
        if idx and all(1 <= i <= len(SCENARIOS) for i in idx):
            break
        _say(f"    Please give numbers between 1 and {len(SCENARIOS)}, e.g. 1,2", fg="red")
    chosen: list[ScenarioChoice] = []
    for i in idx:
        key, op, par, unit, _desc, s_hi, e_hi = SCENARIOS[i - 1]
        top = 1.0 if par in ("rate", "fraction") else 3.0
        _say(f"  {key} ({unit})")
        hi = _float("    Explore up to", s_hi, lo=1e-9, hi=top)
        env = _float("    The model MUST handle up to", min(e_hi, hi), lo=0.0, hi=hi)
        feats = None
        if op == "affine_shift":  # needs an explicit feature list
            feats = list(names or [])
            if not feats:
                _say("    No feature names known; skipping drift.", fg="yellow")
                continue
        chosen.append(ScenarioChoice(key, op, par, hi, env, feats))
    if not chosen:
        raise typer.BadParameter("no scenarios chosen")

    # ---- 6. budget and output
    _say("\n6. Budget", bold=True)
    budget = _choose(
        "How thorough?",
        [f"{k} ({v[0]} search + {v[1]} holdout evaluations)" for k, v in BUDGETS.items()],
        "2",
    ).split(" ")[0]
    stem = source.get("name") or Path(str(source.get("path", "run"))).stem
    output = str(typer.prompt("Output folder for results", default=f"robustera_runs/{stem}"))
    return Answers(
        source=source,
        task=task,
        model=model,
        split=split,
        metric=metric,
        threshold=threshold,
        scenarios=chosen,
        budget=budget,
        seed=0,
        output=output,
        notes=notes,
    )
