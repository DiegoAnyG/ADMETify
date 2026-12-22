"""Tests for Phase 3: 4-family QSAR models, uncertainty intervals, Layer C ADME, and curation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV

from core.adme_layer import CoreAdmeRegistry
from core.chemistry import standardize_smiles
from core.qsar import (
    QsarModelRegistry,
    QsarPic50Registry,
    build_candidate_pipelines,
    build_regressor_pipelines,
    compute_classifier_uncertainty,
    compute_regression_interval,
)

ROOT = Path(__file__).resolve().parent.parent


def test_phase3_classifier_and_regressor_families_fit_and_calibrate() -> None:
    rng = np.random.default_rng(123)
    n = 120
    X = np.zeros((n, 2058), dtype=np.float32)
    y_cls = np.array([1 if i % 2 == 0 else 0 for i in range(n)], dtype=np.int32)
    X[y_cls == 1, :8] = 1.0
    X[y_cls == 0, 8:16] = 1.0
    X[:, 2048:] = rng.normal(size=(n, 10)).astype(np.float32)
    X[y_cls == 1, 2048] += 1.2

    cands = build_candidate_pipelines(include_phase3=True)
    assert {"logistic_l2", "random_forest", "grad_boost", "mlp_relu"}.issubset(cands.keys())

    for name in ("grad_boost", "mlp_relu"):
        cal = CalibratedClassifierCV(cands[name], method="sigmoid", cv=2)
        cal.fit(X, y_cls)
        probs = cal.predict_proba(X[:10])[:, 1]
        assert probs.shape == (10,)
        assert np.all((probs >= 0.0) & (probs <= 1.0))

    y_reg = 5.0 + 1.5 * X[:, 0] - 0.8 * X[:, 8] + 0.2 * X[:, 2048]
    rcands = build_regressor_pipelines(include_phase3=True)
    assert {"ridge", "rf_regressor", "grad_boost_reg", "mlp_reg"}.issubset(rcands.keys())
    for name in ("grad_boost_reg", "mlp_reg"):
        est = rcands[name].fit(X, y_reg)
        preds = est.predict(X[:8])
        assert preds.shape == (8,)
        assert np.all(np.isfinite(preds))


def test_uncertainty_helpers_and_registries() -> None:
    u_low = compute_classifier_uncertainty([0.82, 0.84, 0.83], "high_confidence", target_ece=0.05)
    u_ood = compute_classifier_uncertainty([0.60, 0.85, 0.45], "out_of_domain", target_ece=0.12)
    assert u_low["uncertainty_tier"] == "low"
    assert u_ood["uncertainty_tier"] == "high"
    assert u_ood["prob_std"] > u_low["prob_std"]

    iv_hc = compute_regression_interval(6.0, 0.8, "high_confidence")
    iv_bd = compute_regression_interval(6.0, 0.8, "borderline_extrapolation")
    assert iv_bd["half_width_90"] > iv_hc["half_width_90"]

    qreg = QsarModelRegistry.load()
    assert qreg is not None
    apap = standardize_smiles("CC(=O)Nc1ccc(O)cc1", name="Acetaminophen")
    qpred = qreg.predict_inhibitor_prob("CYP3A4", apap)
    assert qpred is not None
    assert "prob_std" in qpred and qpred["prob_std"] >= 0.0
    lo, hi = qpred["prob_interval_90"]
    assert 0.0 <= lo <= qpred["probability"] <= hi <= 1.0
    assert qpred["uncertainty_tier"] in {"low", "moderate", "high"}

    preg = QsarPic50Registry.load()
    assert preg is not None
    ppred = preg.predict_pic50("CYP3A4", apap)
    assert ppred is not None
    plo, phi = ppred["pic50_interval_90"]
    assert 2.0 <= plo <= ppred["pic50"] <= phi <= 11.0
    ilo, ihi = ppred["ic50_interval_90_uM"]
    assert ilo <= ppred["ic50_uM"] <= ihi


def test_layer_c_core_adme_predictions_and_artifacts() -> None:
    adme_reg = CoreAdmeRegistry.load()
    assert adme_reg is not None, "Run scripts/train_layer_c_adme.py to generate models/layer_c_adme.joblib"
    expected_keys = {"solubility_aqsoldb", "caco2_wang", "ppbr_az", "clearance_hepatocyte_az"}
    assert expected_keys.issubset(adme_reg.models.keys())

    caffeine = standardize_smiles("Cn1cnc2c1c(=O)n(C)c(=O)n2C", name="Caffeine")
    res = adme_reg.predict_compound(caffeine)
    assert expected_keys.issubset(res.keys())
    sol = res["solubility_aqsoldb"]
    assert sol["interval_90"][0] <= sol["log_s"] <= sol["interval_90"][1]
    assert sol["ad_confidence_tier"] in {"high_confidence", "borderline_extrapolation", "out_of_domain"}
    ppbr = res["ppbr_az"]
    assert 0.0 <= ppbr["ppbr_percent"] <= 99.9
    assert ppbr["interval_90"][0] <= ppbr["ppbr_percent"] <= ppbr["interval_90"][1]
    cl = res["clearance_hepatocyte_az"]
    assert cl["interval_90_clint"][0] <= cl["clint_uL_min_1e6cells"] <= cl["interval_90_clint"][1]


def test_phase3_manifests_and_reports_exist() -> None:
    for rel in (
        "models/layer_c_metrics.json",
        "models/phase3_curation_manifest.json",
        "models/phase3_model_selection_report.json",
    ):
        path = ROOT / rel
        assert path.exists(), f"Missing Phase 3 artifact: {rel}"

    manifest = json.loads((ROOT / "models" / "phase3_curation_manifest.json").read_text(encoding="utf-8"))
    assert manifest["zero_leakage_enforced"] is True
    assert manifest["forbidden_smiles_count"] >= 130
    assert (ROOT / "benchmarks" / "results" / "phase3_model_and_data_gains.png").exists()
