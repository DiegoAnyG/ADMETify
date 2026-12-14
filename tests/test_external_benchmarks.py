"""Tests for external clinical benchmark cohorts, FDA DDI pairs, and BulkTanimoto caching."""

from __future__ import annotations

import json
from pathlib import Path

from benchmarks.run_external_benchmarks import (
    DEFAULT_FDA_DDI_PATH,
    DEFAULT_RESULTS_DIR,
    evaluate_fda_ddi_cohort,
)
from core.chemistry import standardize_smiles
from core.qsar import QsarModelRegistry


def test_fda_ddi_cohort_schema_and_in_domain_validity():
    payload = json.loads(DEFAULT_FDA_DDI_PATH.read_text(encoding="utf-8"))
    pairs = payload["pairs"]
    assert len(pairs) >= 50
    n_pos = sum(1 for p in pairs if p["label"] == 1)
    n_neg = sum(1 for p in pairs if p["label"] == 0)
    assert n_pos >= 25
    assert n_neg >= 25

    for pair in pairs:
        for side in ("drug_a", "drug_b"):
            std = standardize_smiles(pair[side]["smiles"], name=pair[side]["name"])
            assert std.applicability_domain["in_domain"] is True


def test_evaluate_fda_ddi_cohort_offline():
    metrics = evaluate_fda_ddi_cohort(DEFAULT_FDA_DDI_PATH)
    assert metrics["n"] >= 50
    assert metrics["roc_auc"] >= 0.80
    assert metrics["pr_auc"] >= 0.80
    assert metrics["mcc"] >= 0.50


def test_persisted_external_benchmark_artifacts_and_schema():
    summary_path = DEFAULT_RESULTS_DIR / "external_benchmark_summary.json"
    svg_path = DEFAULT_RESULTS_DIR / "external_roc_pr_curves.svg"
    png_path = DEFAULT_RESULTS_DIR / "external_roc_pr_curves.png"

    assert summary_path.exists()
    assert svg_path.exists() and svg_path.stat().st_size > 1024
    assert png_path.exists() and png_path.stat().st_size > 1024

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for key in ("b3db", "tdc_herg", "tdc_pgp", "tdc_dili", "fda_ddi"):
        assert key in summary

    assert summary["b3db"]["n"] >= 7000
    assert summary["b3db"]["roc_auc"] >= 0.75
    assert summary["tdc_herg"]["cohorts"]["novel_only"]["roc_auc"] >= 0.80
    assert summary["tdc_pgp"]["cohorts"]["novel_only"]["roc_auc"] >= 0.85
    assert summary["fda_ddi"]["roc_auc"] >= 0.85
    assert "organ_liver_full" in summary["tdc_dili"]


def test_qsar_bulk_tanimoto_cache_is_deterministic():
    registry = QsarModelRegistry.load()
    assert registry is not None
    probe = standardize_smiles("COc1ccc(CCN2CCC(Nc3nc4ccccc4n3Cc3ccc(F)cc3)CC2)cc1", name="Astemizole")
    first = registry.predict_inhibitor_prob("hERG", probe)
    second = registry.predict_inhibitor_prob("hERG", probe)
    assert first == second
    assert "hERG" in registry._decoded_fps_cache


def test_persisted_ad_degradation_artifacts_and_monotonic_gain():
    json_path = DEFAULT_RESULTS_DIR / "ad_degradation_analysis.json"
    svg_path = DEFAULT_RESULTS_DIR / "ad_degradation_curves.svg"
    png_path = DEFAULT_RESULTS_DIR / "ad_degradation_curves.png"

    assert json_path.exists()
    assert svg_path.exists() and svg_path.stat().st_size > 1024
    assert png_path.exists() and png_path.stat().st_size > 1024

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["similarity_bins"] == ["<0.30", "0.30-0.50", "0.50-0.70", ">=0.70"]
    for sym in ("hERG", "P-gp"):
        tdata = payload["targets"][sym]
        assert tdata["n_novel"] >= 500
        low_auc = tdata["bins"]["<0.30"]["roc_auc"]
        high_auc = tdata["bins"][">=0.70"]["roc_auc"]
        if low_auc is not None and high_auc is not None:
            assert high_auc > low_auc
        all_cov = tdata["selective_curve"][0]
        high_conf = next(p for p in tdata["selective_curve"] if p["min_tanimoto"] == 0.45)
        assert high_conf["coverage"] < all_cov["coverage"]
        assert high_conf["roc_auc"] >= all_cov["roc_auc"]
