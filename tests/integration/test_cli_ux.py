"""The setup wizard (`robustera init`) and the readable terminal output.

The key guarantee: the wizard only writes a config, so a wizard-written config and the
equivalent hand-written one give identical runs; and the readable output never changes
what scripts receive (JSON whenever stdout is not a terminal)."""

import io
import json
import pickle
import re

import numpy as np
import pytest
from typer.testing import CliRunner

from robustera.cli.config import load_config
from robustera.cli.main import app
from robustera.cli.render import Progress, in_envelope, render_replay, render_run, resolve_format
from robustera.cli.wizard import (
    Answers,
    ScenarioChoice,
    _flow,
    config_text,
    sha256_of,
    suggest_task,
    suggest_threshold,
)

runner = CliRunner()

# sklearn breast_cancer, defaults, f1_macro, measure the clean score, accept the suggested
# threshold, missing + noise with default ranges, quick budget, default output folder
SKLEARN_ANSWERS = "4\n1\n\n\n\n3\n\n\n\n\n\n\n\n1\n\n"

HAND_WRITTEN = """
task: classification
data:
  source: {type: sklearn, name: breast_cancer}
  split: {train: 0.4, search: 0.3, confirm: 0.3, seed: 0}
model:
  estimator: HistGradientBoostingClassifier
  params: {random_state: 0}
gates: [{metric: f1_macro, threshold: 0.9}]
scenarios:
  - {operator: mcar, name: missing, params: {rate: [0.0, 0.5]}}
  - {operator: gaussian_noise, name: noise, params: {scale: [0.0, 1.0]}}
envelope: {missing.rate: [0.0, 0.1], noise.scale: [0.0, 0.25]}
budget: {max_evaluations: 30, confirmation_evaluations: 6}
seed: 0
output: robustera_runs/breast_cancer
reports: [html, json, csv]
"""


def _init(tmp_path, answers, *args):
    cfg = tmp_path / "robustera.yaml"
    r = runner.invoke(app, ["init", "-o", str(cfg), *args], input=answers)
    return r, cfg


# --------------------------------------------------------------------------- wizard
def test_wizard_config_equals_hand_written(tmp_path):
    r, cfg = _init(tmp_path, SKLEARN_ANSWERS, "--no-check")
    assert r.exit_code == 0, r.output
    assert "Clean f1_macro on the search data: 0.9567" in r.output
    hand = tmp_path / "hand.yaml"
    hand.write_text(HAND_WRITTEN, encoding="utf-8")
    a, _ = load_config(cfg)
    b, _ = load_config(hand)
    assert a.model_dump() == b.model_dump()


@pytest.mark.slow
def test_wizard_and_hand_written_runs_are_identical(tmp_path):
    _, cfg = _init(tmp_path, SKLEARN_ANSWERS, "--no-check")
    hand = tmp_path / "hand.yaml"
    hand.write_text(HAND_WRITTEN, encoding="utf-8")
    outs = []
    for c, name in ((cfg, "wiz"), (hand, "hand")):
        r = runner.invoke(app, ["run", str(c), "-q", "-o", str(tmp_path / name)])
        assert r.exit_code in (0, 1), r.output
        outs.append(json.loads(r.stdout))
        assert outs[-1]["output"] == str(tmp_path / name)
    assert outs[0]["decision"] == outs[1]["decision"]
    assert outs[0]["reasons"] == outs[1]["reasons"]

    def recs(name):
        lines = (tmp_path / name / "records.jsonl").read_text(encoding="utf-8").splitlines()
        return [(d["key"], d.get("metrics"), d.get("status")) for d in map(json.loads, lines)]

    assert recs("wiz") == recs("hand")


def test_wizard_csv_text_columns_and_drift(tmp_path):
    rng = np.random.default_rng(0)
    n = 300
    x0, x1 = rng.standard_normal(n), rng.standard_normal(n)
    lab = (x0 + 0.3 * x1 > 0).astype(int)
    rows = ["x0,x1,city,label"] + [
        f"{a:.5f},{b:.5f},{'ab'[i % 2]},{c}" for i, (a, b, c) in enumerate(zip(x0, x1, lab))
    ]
    data = tmp_path / "data.csv"
    data.write_text("\n".join(rows) + "\n", encoding="utf-8")
    answers = (
        "\n".join(
            [
                "1",
                str(data),  # csv, path
                "nope",
                "label",  # wrong column is asked again
                "y",  # leave the text column out
                "",  # task (suggested: classification)
                "",
                "",  # train, default model
                "1",
                "n",
                "0.7",  # accuracy, do not measure, threshold
                "1,3",  # missing + drift
                "",
                "",
                "",
                "",  # default ranges
                "1",
                "",  # quick budget, default output
            ]
        )
        + "\n"
    )
    r, cfg = _init(tmp_path, answers, "--check")
    assert r.exit_code == 0, r.output
    assert "That is not one of the columns" in r.output
    assert "Config is valid" in r.output
    c, _ = load_config(cfg)
    assert c.data.source.features == ["x0", "x1"]
    assert c.task == "classification"
    drift = next(s for s in c.scenarios if s["operator"] == "affine_shift")
    assert drift["config"]["features"] == ["x0", "x1"]
    assert c.envelope == {"missing.rate": [0.0, 0.1], "drift.shift": [0.0, 0.25]}
    assert c.data.source.path == "data.csv"  # relative to the config file
    assert "text columns left out" in cfg.read_text(encoding="utf-8")


def test_wizard_pickle_model_is_hash_pinned_and_not_loaded(tmp_path):
    from sklearn.linear_model import LogisticRegression

    X = np.random.default_rng(1).standard_normal((200, 3))
    m = LogisticRegression().fit(X, (X[:, 0] > 0).astype(int))
    mp = tmp_path / "model.pkl"
    mp.write_bytes(pickle.dumps(m))
    np.savez(tmp_path / "d.npz", X=X, y=(X[:, 0] > 0).astype(int))
    answers = (
        "\n".join(
            [
                "3",
                str(tmp_path / "d.npz"),
                "",  # npz, task
                "2",
                str(mp),  # pickle model
                "1",
                "",  # accuracy; no default threshold: asked again
                "0.8",
                "2",
                "",
                "",  # threshold, noise, ranges
                "1",
                "",
            ]
        )
        + "\n"
    )
    r, cfg = _init(tmp_path, answers, "--no-check")
    assert r.exit_code == 0, r.output
    assert "Train the model now" not in r.output  # never offers to load the pickle
    c, _ = load_config(cfg)
    assert c.model.pickle == "model.pkl"
    assert c.model.sha256 == sha256_of(mp)
    assert c.data.split.train == 0.0
    assert "--trust-model" in r.output


def test_wizard_rejects_envelope_beyond_range(tmp_path):
    answers = "4\n1\n\n\n\n1\nn\n0.9\n1\n0.3\n0.5\n0.2\n1\n\n"
    r, cfg = _init(tmp_path, answers, "--no-check")
    assert r.exit_code == 0, r.output
    assert "Please enter a number between 0.0 and 0.3" in r.output
    c, _ = load_config(cfg)
    assert c.envelope == {"missing.rate": [0.0, 0.2]}


def test_wizard_does_not_overwrite_without_consent(tmp_path):
    cfg = tmp_path / "robustera.yaml"
    cfg.write_text("keep me", encoding="utf-8")
    r = runner.invoke(app, ["init", "-o", str(cfg)], input="n\n")
    assert r.exit_code == 2
    assert cfg.read_text(encoding="utf-8") == "keep me"


def test_wizard_helpers():
    assert suggest_task(np.array([0, 1, 1, 0])) == "classification"
    assert suggest_task(np.array(["a", "b"], dtype=object)) == "classification"
    assert suggest_task(np.linspace(0, 1, 50)) == "regression"
    assert suggest_threshold(0.9567, "f1_macro") == 0.9
    assert suggest_threshold(2.0, "rmse") == 2.4
    for v in (0.5, 0, "a: b", [0.0, 0.2], {"x": [0, 1]}, True):
        import yaml

        assert yaml.safe_load(_flow(v)) == v
    from robustera.cli.wizard import _guess_label

    assert _guess_label(["a", "b", "Label"]) == "Label"
    assert _guess_label(["x", "target", "y"]) == "target"  # first conventional name wins
    assert _guess_label(["a", "b"]) is None


def test_config_text_is_valid_for_every_scenario_kind(tmp_path):
    a = Answers(
        source={"type": "sklearn", "name": "wine"},
        task="classification",
        model={
            "estimator": "LogisticRegression",
            "preprocess": ["SimpleImputer", "StandardScaler"],
        },
        split={"train": 0.4, "search": 0.3, "confirm": 0.3, "seed": 0},
        metric="accuracy",
        threshold=0.8,
        budget="thorough",
        output="out dir/x",
        scenarios=[
            ScenarioChoice("missing", "mcar", "rate", 0.5, 0.1),
            ScenarioChoice("noise", "gaussian_noise", "scale", 1.0, 0.25),
            ScenarioChoice("drift", "affine_shift", "shift", 1.0, 0.25, ["alcohol"]),
            ScenarioChoice("outage", "feature_dropout", "fraction", 0.5, 0.1),
        ],
        notes=["a note: with a colon"],
    )
    p = tmp_path / "c.yaml"
    p.write_text(config_text(a), encoding="utf-8")
    c, _ = load_config(p)
    assert c.budget.max_evaluations == 150 and c.output == "out dir/x"
    assert len(c.scenarios) == 4
    r = runner.invoke(app, ["validate", str(p), "-f", "json"])
    assert r.exit_code == 0, r.output
    assert json.loads(r.stdout)["valid"] is True


# --------------------------------------------------------------------------- output
def _doc(decision="fail", envelope=True, confirmed_inside=True):
    scen = [
        {
            "values": {"m.rate": 0.1},
            "description": "mcar(rate=0.1)",
            "confirmed": confirmed_inside,
            "p_adjusted": 0.001,
            "metrics": {"accuracy": 0.7},
        },
        {
            "values": {"m.rate": 0.5},
            "description": "mcar(rate=0.5)",
            "confirmed": True,
            "p_adjusted": 0.0001,
            "metrics": {"accuracy": 0.5},
        },
    ]
    return {
        "decision": decision,
        "reasons": ["a reason"],
        "summary": {
            "gates": [{"metric": "accuracy", "threshold": 0.8}],
            "baseline_confirm": {"accuracy": 0.9},
            "evaluations": 10,
            "confirm_evaluations": 2,
            "seconds": 1.5,
            "stop_reason": "converged",
        },
        "manifest": {
            "run_spec": {"envelope": {"m.rate": [0, 0.2]} if envelope else None},
            "space": {"dimensions": [{"name": "m.rate", "kind": "float"}]},
        },
        "confirmation": {"scenarios": scen, "family_size": 2, "alpha": 0.05, "correction": "holm"},
        "atlas": {"least_severe_failure": {"description": "mcar(rate=0.08)"}},
    }


def test_render_run_separates_inside_and_outside_envelope():
    t = render_run(_doc(), colour=False)
    assert "RESULT: FAIL   (exit code 1)" in t
    assert "Confirmed failures inside the envelope: 1" in t
    assert "Confirmed failures outside it (reported, not blocking): 1" in t
    assert "accuracy >= 0.8" in t or "accuracy ≥ 0.8" in t
    assert "\x1b[" not in t
    t2 = render_run(_doc("pass", confirmed_inside=False), colour=False)
    assert "Confirmed failures inside the envelope: none" in t2
    t3 = render_run(_doc("pass", envelope=False), colour=False)
    assert "none declared" in t3 and "Confirmed failures on the holdout: 2" in t3
    assert "\x1b[" in render_run(_doc(), colour=True)


def test_in_envelope_matches_runner_rule():
    kinds = {"a": "float", "c": "categorical"}
    env = {"a": [0, 0.2], "c": ["x", "y"]}
    assert in_envelope({"a": 0.2, "c": "x"}, env, kinds)
    assert not in_envelope({"a": 0.21, "c": "x"}, env, kinds)
    assert not in_envelope({"a": 0.1, "c": "z"}, env, kinds)
    assert not in_envelope({"a": 0.1}, None, kinds)


def test_no_color_env(monkeypatch):
    class Tty(io.StringIO):
        def isatty(self):
            return True

    monkeypatch.setenv("NO_COLOR", "1")
    assert "\x1b[" not in render_run(_doc(), stream=Tty())
    monkeypatch.delenv("NO_COLOR")
    assert "\x1b[" in render_run(_doc(), stream=Tty())
    assert resolve_format("auto", Tty()) == "text"
    assert resolve_format("auto", io.StringIO()) == "json"


def test_render_replay():
    ok = render_replay(
        {"ok": True, "n_checked": 3, "n_matched": 3, "conclusions_verified": True}, colour=False
    )
    assert "REPLAY OK: 3 of 3" in ok
    bad = render_replay(
        {"ok": False, "n_checked": 3, "n_matched": 2, "mismatches": ["record 4: metric differs"]},
        colour=False,
    )
    assert "REPLAY MISMATCH" in bad and "record 4" in bad


def test_progress_line():
    class Tty(io.StringIO):
        encoding = "utf-8"

        def isatty(self):
            return True

    class R:
        def __init__(self, phase, split="search", status="pass"):
            self.phase, self.split, self.status = phase, split, status
            self.failed = status == "fail"

    s = Tty()
    p = Progress(10, 2, stream=s, colour=False)
    for r in [R("baseline"), R("initial"), R("search", status="fail"), R("confirm", "confirm")]:
        p.update(r)
    out = s.getvalue()
    assert "search 2/10" in out and "holdout 1/2" in out and "failures seen 1" in out
    p.close()
    assert s.getvalue().endswith("\r")


# --------------------------------------------------------------------------- commands
BASE = """
task: classification
data:
  source: {type: sklearn, name: breast_cancer}
  split: {train: 0.4, search: 0.3, confirm: 0.3, seed: 0}
model: {estimator: HistGradientBoostingClassifier, params: {random_state: 0}}
gates: [{metric: f1_macro, threshold: 0.9}]
scenarios: [{operator: mcar, name: missing, params: {rate: [0.0, 0.5]}}]
envelope: {missing.rate: [0.0, 0.1]}
budget: {max_evaluations: 10, confirmation_evaluations: 3}
n_boot: 50
sweep_points: 0
output: out
reports: [html, json]
"""


def test_run_show_open_and_formats(tmp_path, monkeypatch):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(BASE, encoding="utf-8")
    r = runner.invoke(app, ["run", str(cfg), "-q"])  # not a terminal: JSON, as before
    assert r.exit_code in (0, 1), r.output
    js = json.loads(r.stdout)
    assert set(js) == {"decision", "reasons", "observed_failures", "confirmed_failures", "output"}
    out = tmp_path / "out"
    t = runner.invoke(app, ["show", str(out), "-f", "text"])
    assert t.exit_code == 0 and f"RESULT: {js['decision'].upper()}" in t.stdout
    assert "robustera open" in t.stdout
    j = runner.invoke(app, ["show", str(out / "report.json"), "-f", "json"])
    assert json.loads(j.stdout)["decision"] == js["decision"]
    rt = runner.invoke(app, ["run", str(cfg), "-q", "-f", "text", "-o", str(tmp_path / "o2")])
    assert "RESULT:" in rt.stdout and rt.exit_code == r.exit_code

    opened = []
    monkeypatch.setattr("webbrowser.open", lambda uri: opened.append(uri) or True)
    o = runner.invoke(app, ["open", str(out)])
    assert o.exit_code == 0 and opened and opened[0].startswith("file://")
    assert opened[0].endswith("report.html")
    (tmp_path / "empty").mkdir()
    assert runner.invoke(app, ["open", str(tmp_path / "empty")]).exit_code == 2
    assert runner.invoke(app, ["show", str(tmp_path / "empty")]).exit_code == 2
    v = runner.invoke(app, ["validate", str(cfg), "-f", "text"])
    assert v.exit_code == 0 and "Config is valid" in v.stdout
    rp = runner.invoke(app, ["replay", str(out), "-f", "text"])
    assert rp.exit_code == 0 and "REPLAY OK" in rp.stdout
    assert runner.invoke(app, ["show", str(out), "-f", "xml"]).exit_code != 0


# --------------------------------------------------------------------------- edge cases
def _csv(path, header, n=200):
    rng = np.random.default_rng(3)
    x0 = rng.standard_normal(n)
    lab = (x0 > 0).astype(int)
    lines = [",".join(header)]
    lines += [f"{a:.5f},{'ab'[i % 2]},{c}" for i, (a, c) in enumerate(zip(x0, lab))]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def test_column_names_cannot_inject_config_keys(tmp_path):
    data = tmp_path / "evil.csv"
    _csv(data, ["x0", '"city\nconfirm: {alpha: 0.5, correction: none}"', "label"])
    answers = "1\n" + str(data) + "\nlabel\ny\n\n\n\n1\nn\n0.7\n2\n\n\n1\n\n"
    r, cfg = _init(tmp_path, answers, "--no-check")
    assert r.exit_code == 0, r.output
    c, _ = load_config(cfg)
    assert c.confirm.alpha == 0.05 and c.confirm.correction == "holm"
    text = cfg.read_text(encoding="utf-8")
    assert "city\\nconfirm" in text  # shown escaped inside the comment
    assert all(not ln.startswith("confirm") for ln in text.splitlines())


def test_measuring_needs_no_probe_file(tmp_path):
    cfg = tmp_path / "new" / "dir" / "robustera.yaml"
    r = runner.invoke(app, ["init", "-o", str(cfg), "--no-check"], input=SKLEARN_ANSWERS)
    assert r.exit_code == 0, r.output
    assert "Clean f1_macro on the search data: 0.9567" in r.output
    assert sorted(p.name for p in cfg.parent.iterdir()) == ["robustera.yaml"]


def test_no_color_in_the_wizard(tmp_path, monkeypatch):
    r = runner.invoke(
        app,
        ["init", "-o", str(tmp_path / "a.yaml"), "--no-check"],
        input=SKLEARN_ANSWERS,
        color=True,
    )
    assert "\x1b[" in r.output
    monkeypatch.setenv("NO_COLOR", "1")
    r = runner.invoke(
        app,
        ["init", "-o", str(tmp_path / "b.yaml"), "--no-check"],
        input=SKLEARN_ANSWERS,
        color=True,
    )
    assert r.exit_code == 0 and "\x1b[" not in r.output


def test_progress_counts_failures_like_the_summary():
    class R:
        def __init__(self, failed, status):
            self.phase, self.split, self.failed, self.status = "search", "search", failed, status

    s = io.StringIO()
    p = Progress(5, 0, stream=s, colour=False)
    for r in [R(True, "uncertain"), R(True, "fail"), R(None, "error"), R(False, "pass")]:
        p.update(r)
    assert p.failures == 3


def test_cancel_writes_nothing(tmp_path):
    r, cfg = _init(tmp_path, "4\n1\n", "--no-check")  # input ends mid-way (EOF)
    assert r.exit_code == 130
    assert not cfg.exists()


def test_suggested_threshold_floor_is_exact():
    for k in range(5, 100):
        assert suggest_threshold(k / 100, "accuracy") == (k - 5) / 100


@pytest.mark.skipif(
    not hasattr(__import__("os"), "geteuid") or __import__("os").geteuid() == 0,
    reason="needs a non-root POSIX user",
)
def test_unwritable_output_fails_before_questions(tmp_path):
    ro = tmp_path / "ro"
    ro.mkdir()
    ro.chmod(0o500)
    try:
        r = runner.invoke(app, ["init", "-o", str(ro / "x.yaml")], input=SKLEARN_ANSWERS)
    finally:
        ro.chmod(0o700)
    assert r.exit_code == 2
    assert "Data source" not in r.output


def test_summary_details():
    doc = _doc()
    doc["confirmation"]["scenarios"] = [
        {
            "values": {"m.rate": 0.1 + i / 100},
            "description": f"s{i}",
            "confirmed": True,
            "p_adjusted": p,
            "metrics": {},
            "status": st,
        }
        for i, (p, st) in enumerate([(0.04, "fail"), (0.0, "error"), (0.01, "fail")] * 3)
    ]
    t = render_run(doc, "/tmp/a dir", colour=False)
    body = t.split("Confirmed failures inside the envelope: 9")[1]
    assert body.index("s1") < body.index("s2")  # p = 0 first
    assert "(model error on the holdout)" in t
    assert "... and 4 more (see the report)" in t
    assert "robustera replay '/tmp/a dir'" in t


def test_impractical_alpha_is_refused_before_running(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(BASE + "confirm: {alpha: 1.0e-300}\n", encoding="utf-8")
    r = runner.invoke(app, ["run", str(cfg), "-q"])
    assert r.exit_code == 2 and "bootstrap replicates" in r.output
    v = runner.invoke(app, ["validate", str(cfg), "-f", "json"])
    assert v.exit_code == 2 and "bootstrap replicates" in v.output


BREAKERS = [
    "\n",
    "\r",
    "\r\n",
    "\x85",
    "\u2028",
    "\u2029",
    "\x0b",
    "\x0c",
    "\x1b",
    "\x00",
    "\t",
    "\ufeff",
    "\x9b",
    "\x80",
    "\ufffe",
]


@pytest.mark.parametrize("c", BREAKERS, ids=[repr(c) for c in BREAKERS])
def test_safe_text_escapes_every_unsafe_character(c):
    import yaml

    from robustera.cli.wizard import safe_text

    t = safe_text(f"a{c}b")
    assert all(ch not in t for ch in c)
    assert yaml.safe_load(f"# {t}\nk: 1") == {"k": 1}
    assert safe_text("naïve 日本 é") == "naïve 日本 é"


def test_c1_column_name_end_to_end(tmp_path):
    data = tmp_path / "c1.csv"
    _csv(data, ["x0", "ci\x9bty\ufffe", "label"])
    answers = "1\n" + str(data) + "\nlabel\ny\n\n\n\n1\nn\n0.7\n2\n\n\n1\n\n"
    r, cfg = _init(tmp_path, answers, "--no-check")
    assert r.exit_code == 0, r.output
    assert "\x9b" not in r.output
    load_config(cfg)


def test_render_run_wraps_long_reasons_with_hanging_indent():
    doc = _doc()
    doc["reasons"] = ["word " * 60]
    t = render_run(doc, colour=False, width=60)
    lines = [ln for ln in t.splitlines() if "word" in ln]
    assert len(lines) > 1
    assert all(len(ln) <= 60 for ln in lines)
    assert lines[0].startswith("   ") and all(ln.startswith("     word") for ln in lines[1:])


def test_cli_help_groups_commands():
    r = CliRunner().invoke(app, ["--help"], env={"COLUMNS": "100"})
    assert r.exit_code == 0
    for panel in ("Start here", "Results", "More"):
        assert panel in r.output
    # first word of each line, whatever border characters the terminal renders (Unicode
    # box lines locally, ASCII on CI runners)
    commands = {"init", "run", "validate", "replay", "show", "open", "compare"}
    # Rich adds colour codes when it detects CI (GitHub Actions), so strip them first
    plain = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", r.output)
    rows = [m.group(1) for ln in plain.splitlines() if (m := re.match(r"^\W*([a-z]+)\s", ln))]
    rows = [w for w in rows if w in commands]
    assert rows.index("init") < rows.index("run") < rows.index("replay") < rows.index("compare")
