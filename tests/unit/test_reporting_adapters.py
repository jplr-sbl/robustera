"""Export formats, value formatting and adapter error paths."""

import json
import warnings

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from robustera import StressTest
from robustera.adapters.sklearn import SklearnAdapter
from robustera.core.errors import AdapterError
from robustera.reporting import export, save_bundle
from robustera.reporting.html import _fmt, render_html


@pytest.fixture(scope="module")
def result(small_clf):
    m, Xs, ys, Xc, yc = small_clf
    sc = [
        {"operator": "gaussian_noise", "params": {"scale": [0, 2.0]}},
        {"operator": "mcar", "params": {"rate": [0, 0.4]}},
    ]
    return StressTest(m, scenarios=sc).run(
        Xs, ys, confirm=(Xc, yc), metric="accuracy", threshold=0.8, budget=10, n_boot=30
    )


@pytest.mark.parametrize("suffix", [".html", ".json", ".csv", ".tex", ".svg"])
def test_export_formats(result, tmp_path, suffix):
    p = export(result, tmp_path / f"r{suffix}")
    assert p.exists() and p.stat().st_size > 0
    if suffix == ".json":
        assert json.loads(p.read_text(encoding="utf-8"))["decision"] == result.decision


def test_export_directory_and_unknown(result, tmp_path):
    d = export(result, tmp_path / "bundle")
    assert {"manifest.json", "report.json", "records.jsonl"} <= {f.name for f in d.iterdir()}
    with pytest.raises(ValueError, match="unsupported export format"):
        export(result, tmp_path / "r.docx")
    with pytest.raises(ValueError, match="unknown report formats"):
        save_bundle(result, tmp_path / "b2", ["html", "xlsx"])


def test_bundle_subset_formats(result, tmp_path):
    d = save_bundle(result, tmp_path / "b", ["csv"])
    names = {f.name for f in d.iterdir()}
    assert "evaluations.csv" in names and "report.html" not in names and "tables.tex" not in names


def test_fmt_values():
    assert _fmt(None) == "—" and _fmt(True) == "True" and _fmt(np.int64(3)) == "3"
    assert _fmt(float("nan")) == "—" and _fmt(np.float32(0.123456)) == "0.1235"
    assert _fmt("x") == "x"


def test_html_one_and_three_dimensional(small_clf):
    m, Xs, ys, Xc, yc = small_clf
    one = StressTest(
        m, scenarios=[{"operator": "gaussian_noise", "params": {"scale": [0, 2.0]}}]
    ).run(Xs, ys, metric="accuracy", threshold=0.8, budget=6, n_boot=20)
    assert "One-dimensional space" in render_html(one)
    three = StressTest(
        m,
        scenarios=[
            {"operator": "gaussian_noise", "params": {"scale": [0, 2.0]}},
            {"operator": "mcar", "params": {"rate": [0, 0.4]}},
            {
                "operator": "affine_shift",
                "params": {"shift": [0, 2.0]},
                "config": {"features": ["x0", "x1"]},
            },
        ],
    ).run(Xs, ys, metric="accuracy", threshold=0.8, budget=8, n_boot=20, sweep_points=0)
    assert "Projection of the 3-dimensional space" in render_html(three)


def test_sklearn_adapter_errors():
    class NoPredict:
        pass

    with pytest.raises(AdapterError, match="no predict"):
        SklearnAdapter(NoPredict())
    with pytest.raises(AdapterError, match="not fitted"):
        SklearnAdapter(LogisticRegression())

    class Duck:  # not an sklearn estimator, no task hints
        def predict(self, X):
            return np.zeros(len(X))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(AdapterError, match="cannot infer task"):
            SklearnAdapter(Duck())
    assert not caught, [str(w.message) for w in caught]  # no sklearn tag warnings
    with pytest.raises(AdapterError, match="classes_"):
        SklearnAdapter(Duck(), task="classification")
    with pytest.raises(AdapterError, match="unsupported task"):
        SklearnAdapter(Duck(), task="ranking")
    X = np.random.default_rng(0).normal(size=(20, 2))
    reg = SklearnAdapter(LinearRegression().fit(X, X[:, 0]))
    assert reg.capabilities.task == "regression" and reg.classes_ is None
    with pytest.raises(AdapterError, match="no predict_proba"):
        reg.predict_proba(X)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert len(reg.fingerprint()) == 64
