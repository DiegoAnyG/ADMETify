"""Tests for Phase 2 validation: Tobit censored regression, nested CV, calibration, and benchmarks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from core.qsar import (
    bootstrap_binary_metrics_ci,
    bootstrap_regression_metrics_ci,
    compute_calibration_curve,
    nested_scaffold_cv_evaluate,
)
from core.tobit import (
    LeftCensoredTobitRegressor,
    censoring_violation_metrics,
    harrell_censored_c_index,
)

ROOT = Path(__file__).resolve().parent.parent


def test_tobit_analytical_gradient_and_latent_recovery() -> None:
    rng = np.random.default_rng(7)
    n, p = 300, 12
    X = rng.normal(size=(n, p))
    beta_true = rng.normal(scale=0.8, size=p)
    y_star = X @ beta_true + 5.5 + rng.normal(scale=0.6, size=n)
    bound = 4.6
    is_cens = y_star <= bound
    y_obs = np.where(is_cens, bound, y_star)

    model = LeftCensoredTobitRegressor(alpha=10.0)
    theta = np.concatenate([rng.normal(scale=0.2, size=p), [3.0, 1.4]])
    _, grad_ana = model._objective_and_grad(theta, X, y_obs, ~is_cens, is_cens)
    eps = 1e-6
    grad_fd = np.zeros_like(theta)
    for i in range(len(theta)):
        tp = theta.copy()
        tm = theta.copy()
        tp[i] += eps
        tm[i] -= eps
        fp, _ = model._objective_and_grad(tp, X, y_obs, ~is_cens, is_cens)
        fm, _ = model._objective_and_grad(tm, X, y_obs, ~is_cens, is_cens)
        grad_fd[i] = (fp - fm) / (2.0 * eps)

    rel_err = float(np.linalg.norm(grad_ana - grad_fd) / max(np.linalg.norm(grad_fd), 1e-12))
    assert rel_err < 1e-5

    model.fit(X, y_obs, is_censored=is_cens)
    assert model.converged_ is True
    ridge = Ridge(alpha=10.0).fit(X, y_obs)

    tobit_rmse = float(np.sqrt(np.mean((model.predict(X) - y_star) ** 2)))
    ridge_rmse = float(np.sqrt(np.mean((ridge.predict(X) - y_star) ** 2)))
    assert tobit_rmse < ridge_rmse

    tobit_viol = censoring_violation_metrics(y_obs, model.predict(X), is_cens)
    ridge_viol = censoring_violation_metrics(y_obs, ridge.predict(X), is_cens)
    assert tobit_viol["violation_rate"] < ridge_viol["violation_rate"]

    # Pipeline integration check
    pipe = Pipeline(
        [
            ("prep", ColumnTransformer([("s", StandardScaler(), slice(0, p))])),
            ("reg", LeftCensoredTobitRegressor(alpha=10.0)),
        ]
    )
    pipe.fit(X, y_obs, reg__is_censored=is_cens)
    preds = pipe.predict(X[:5])
    assert preds.shape == (5,)
    assert np.all(np.isfinite(preds))
    probs = pipe.named_steps["reg"].predict_censoring_prob(pipe.named_steps["prep"].transform(X[:5]), bound)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_tobit_no_censoring_fallback_and_censored_metrics() -> None:
    rng = np.random.default_rng(11)
    X = rng.normal(size=(80, 5))
    y = X @ np.array([1.0, -0.5, 0.2, 0.0, 0.8]) + 4.0 + rng.normal(scale=0.1, size=80)
    tobit = LeftCensoredTobitRegressor(alpha=1.0).fit(X, y, is_censored=np.zeros(80, dtype=bool))
    ridge = Ridge(alpha=1.0).fit(X, y)
    assert np.allclose(tobit.coef_, ridge.coef_, atol=1e-6)
    assert np.isclose(tobit.intercept_, ridge.intercept_, atol=1e-6)

    # Exact deterministic concordance fixture:
    # idx 0: exact 7.0, idx 1: exact 5.0, idx 2: left-censored <= 4.3
    # Comparable pairs: (0,1), (0,2), (1,2) -> all 3 ordered correctly => C-index = 1.0
    y_fix = np.array([7.0, 5.0, 4.3])
    c_fix = np.array([False, False, True])
    p_good = np.array([6.9, 5.1, 3.8])
    p_bad = np.array([3.8, 5.1, 6.9])
    assert np.isclose(harrell_censored_c_index(y_fix, p_good, c_fix), 1.0)
    assert np.isclose(harrell_censored_c_index(y_fix, p_bad, c_fix), 0.0)
    assert censoring_violation_metrics(y_fix, p_good, c_fix)["violation_rate"] == 0.0
    assert censoring_violation_metrics(y_fix, p_bad, c_fix)["violation_rate"] == 1.0


def test_nested_scaffold_cv_and_calibration_helpers() -> None:
    rng = np.random.default_rng(42)
    n = 90
    X = np.zeros((n, 2058), dtype=np.float32)
    y = np.array([1 if i % 2 == 0 else 0 for i in range(n)], dtype=np.int32)
    # Strong signal in ECFP bits 0..19 + descriptor columns
    X[y == 1, :10] = 1.0
    X[y == 0, 10:20] = 1.0
    X[:, 2048:] = rng.normal(size=(n, 10)).astype(np.float32)
    X[y == 1, 2048] += 1.5
    scaffolds = [f"SCAF_{i // 3}" for i in range(n)]

    res = nested_scaffold_cv_evaluate(
        X, y, scaffolds, outer_splits=3, inner_splits=2, n_bootstrap=100, seed=42
    )
    assert res["n_oof_evaluated"] == n
    assert res["roc_auc"] > 0.90
    assert len(res["roc_auc_ci95"]) == 2 and res["roc_auc_ci95"][0] <= res["roc_auc"] <= res["roc_auc_ci95"][1]
    assert len(res["calibration_bins"]) == 10
    assert sum(b["count"] for b in res["calibration_bins"]) == n
    assert len(res["outer_fold_selections"]) == 3

    cal = compute_calibration_curve(y, np.where(y == 1, 0.9, 0.1), n_bins=10)
    assert sum(b["count"] for b in cal) == n

    bc = bootstrap_binary_metrics_ci(y, np.where(y == 1, 0.9, 0.1), threshold=0.5, n_bootstrap=100)
    assert bc["roc_auc_ci95"] == [1.0, 1.0]

    rc = bootstrap_regression_metrics_ci(np.arange(20, dtype=float), np.arange(20, dtype=float) + 0.1, n_bootstrap=100)
    assert rc["spearman_ci95"][0] > 0.99


def test_external_benchmarks_use_prespecified_thresholds_and_cis() -> None:
    path = ROOT / "benchmarks" / "results" / "external_benchmark_summary.json"
    if not path.exists():
        return
    summary = json.loads(path.read_text(encoding="utf-8"))
    for key in ("b3db", "fda_ddi"):
        m = summary[key]
        assert m["threshold_policy"] == "pre_specified_a_priori"
        for ci_key in ("roc_auc_ci95", "pr_auc_ci95", "mcc_ci95", "sensitivity_ci95", "specificity_ci95"):
            assert ci_key in m and len(m[ci_key]) == 2
    assert summary["tdc_dili"]["organ_liver_full"]["threshold_policy"] == "pre_specified_a_priori"
    assert summary["tdc_herg"]["cohorts"]["novel_only"]["threshold_policy"] == "from_training_scaffold_cv"
    assert summary["tdc_pgp"]["cohorts"]["novel_only"]["threshold_policy"] == "from_training_scaffold_cv"
    assert "calibration_bins" in summary["tdc_herg"]["cohorts"]["novel_only"]
    assert "brier_score_ci95" in summary["tdc_herg"]["cohorts"]["novel_only"]


def test_phase2_reports_exist_and_have_valid_schema() -> None:
    p2_path = ROOT / "models" / "phase2_validation_report.json"
    sens_path = ROOT / "benchmarks" / "results" / "sensitivity_analysis.json"
    assert p2_path.exists(), "Run scripts/run_phase2_validation.py to produce Phase 2 validation report."
    assert sens_path.exists(), "Run benchmarks/run_sensitivity_analysis.py to produce sensitivity report."

    p2 = json.loads(p2_path.read_text(encoding="utf-8"))
    assert p2["summary"]["classifiers"]["n_targets"] == 33
    assert p2["summary"]["pic50_regressors"]["n_targets"] >= 33
    assert "nested_scaffold_cv" in p2["classifiers"]
    assert "temporal_split" in p2["classifiers"]
    assert (ROOT / "benchmarks" / "results" / "per_target_calibration_curves.png").exists()
    assert (ROOT / "benchmarks" / "results" / "phase2_validation_comparison.png").exists()

    sens = json.loads(sens_path.read_text(encoding="utf-8"))
    for key in ("phase2_km", "noise_floor_tau", "ddi_theta", "physiological_multiplier_scale", "pic50_anchor"):
        assert key in sens
