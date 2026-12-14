"""Unit tests for scaffold-validated QSAR classifiers and OECD Model AD gating."""

import json

import numpy as np

from core.admet_bridge import AdmetBridge
from core.chemistry import standardize_smiles
from core.mixture_engine import MixtureEngine
from core.qsar import (
    DEFAULT_QSAR_METRICS_PATH,
    DEFAULT_QSAR_MODEL_PATH,
    QsarModelRegistry,
    featurize_compound,
    murcko_scaffold_smiles,
    scaffold_group_cv_evaluate,
)


def test_scaffold_group_cv_has_zero_scaffold_overlap():
    samples = [
        ("c1ccccc1C(=O)O", 1),
        ("c1ccccc1CC(=O)O", 1),
        ("c1ccccc1CCC(=O)O", 1),
        ("c1ccncc1C(=O)N", 0),
        ("c1ccncc1CC(=O)N", 0),
        ("c1ccncc1CCC(=O)N", 0),
        ("C1CCCCC1C(=O)O", 1),
        ("C1CCCCC1CC(=O)O", 1),
        ("C1CCOCC1CN", 0),
        ("C1CCOCC1CCN", 0),
    ]
    compounds = [standardize_smiles(smi) for smi, _ in samples]
    X = np.vstack([featurize_compound(c) for c in compounds]).astype(np.float32)
    y = np.array([lbl for _, lbl in samples], dtype=np.int32)
    scaffolds = [murcko_scaffold_smiles(c) for c in compounds]

    assert len(set(scaffolds)) >= 4
    metrics = scaffold_group_cv_evaluate(X, y, scaffolds, n_splits=4)
    assert set(metrics.keys()) == {"logistic_l2", "random_forest"}
    for model_metrics in metrics.values():
        assert 0.0 <= model_metrics["roc_auc"] <= 1.0
        assert model_metrics["n_oof_evaluated"] == len(samples)


def test_persisted_qsar_bundle_and_metrics_load_cleanly():
    assert DEFAULT_QSAR_MODEL_PATH.exists()
    assert DEFAULT_QSAR_METRICS_PATH.exists()
    size_mb = DEFAULT_QSAR_MODEL_PATH.stat().st_size / (1024 * 1024)
    assert size_mb < 15.0

    registry = QsarModelRegistry.load()
    assert registry is not None
    assert len(registry.models) >= 13
    for required_target in ("hERG", "BSEP", "P-gp"):
        assert registry.has_model(required_target)

    metrics = json.loads(DEFAULT_QSAR_METRICS_PATH.read_text(encoding="utf-8"))
    assert metrics["zero_benchmark_leakage_enforced"] is True
    assert metrics["stereoisomer_leakage_excluded"] is True
    assert metrics["chiral_fingerprints"] is True
    assert metrics["feature_dim"] == 2058
    assert metrics["calibration_method"] == "sigmoid"
    assert metrics["summary"]["trained_enzymes_count"] >= 13
    assert metrics["summary"]["mean_scaffold_cv_roc_auc"] >= 0.80
    assert metrics["summary"]["mean_brier_score"] <= 0.20
    assert metrics["summary"]["mean_ece"] <= 0.15
    assert metrics["summary"]["mean_nested_mcc"] > metrics["summary"]["mean_fixed_050_mcc"]

    for enz_sym in ("CYP2C19", "CYP2E1"):
        enz_info = metrics["enzymes"][enz_sym]
        winner_metrics = enz_info["candidates"][enz_info["winning_model"]]
        assert winner_metrics["sensitivity"] >= 0.50
        assert winner_metrics["ece"] <= 0.15
        ci_lo, ci_hi = winner_metrics["roc_auc_ci95"]
        assert 0.0 < ci_lo <= winner_metrics["roc_auc"] <= ci_hi <= 1.0


def test_qsar_model_ad_gate_blocks_hydrophilic_extrapolation():
    registry = QsarModelRegistry.load()
    assert registry is not None

    glucose = standardize_smiles("OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O", name="D-Glucose")
    glycine = standardize_smiles("NCC(=O)O", name="Glycine")
    urea = standardize_smiles("NC(N)=O", name="Urea")
    itraconazole = standardize_smiles(
        "CCC(C)n1ncn(-c2ccc(N3CCN(c4ccc(OCC5COC(Cn6cncn6)(c6ccc(Cl)cc6Cl)O5)cc4)CC3)cc2)c1=O",
        name="Itraconazole",
    )

    pred_glucose = registry.predict_inhibitor_prob("COX-1", glucose)
    pred_glycine = registry.predict_inhibitor_prob("COX-1", glycine)
    pred_urea = registry.predict_inhibitor_prob("COX-1", urea)
    pred_itra = registry.predict_inhibitor_prob("CYP3A4", itraconazole)

    assert pred_glucose is not None and pred_glucose["in_descriptor_box"] is False
    assert pred_glucose["in_model_domain"] is False
    assert pred_glycine is not None and pred_glycine["in_descriptor_box"] is False
    assert pred_glycine["in_model_domain"] is False
    assert pred_urea is not None and pred_urea["in_model_domain"] is False
    assert pred_itra is not None and pred_itra["in_model_domain"] is True
    assert pred_itra["probability"] >= 0.50
    assert 0.20 <= pred_itra["threshold"] <= 0.70


def test_mixture_engine_with_qsar_is_order_independent_and_serializable():
    engine = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False), use_qsar=True)
    keto = ("Ketoconazole", "CC(=O)N1CCN(CC1)c2ccc(OCC3COC(Cn4ccnc4)(O3)c5ccc(Cl)cc5Cl)cc2")
    mida = ("Midazolam", "Cc1ncc2n1-c3ccc(Cl)cc3C(=NC2)c4ccccc4F")

    res_ab = engine.evaluate([keto, mida])
    res_ba = engine.evaluate([mida, keto])

    assert res_ab["use_qsar"] is True
    assert res_ab["qsar_models_loaded"] >= 8
    scores_ab = {oid: data["score"] for oid, data in res_ab["organs"].items()}
    scores_ba = {oid: data["score"] for oid, data in res_ba["organs"].items()}
    assert scores_ab == scores_ba
    assert isinstance(json.dumps(res_ab), str)
