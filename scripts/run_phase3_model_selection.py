#!/usr/bin/env python3
"""Phase 3 multi-family outer nested scaffold CV benchmark & principled promotion gate.

Evaluates 4 genuinely distinct classifier families (logistic_l2, random_forest, grad_boost,
mlp_relu) under full outer 5-fold x inner 3-fold Bemis-Murcko scaffold CV across:
  1. The 5 harmonized ChEMBL + PubChem AID 1851 (Veith) CYP targets (zero leakage against
     both the 106 clinical/inactive benchmark SMILES and all 60 FDA DDI pairs).
  2. Key caution/flagship ChEMBL targets (MAO-A, 5-HT2B, hERG, P-gp, COX-1, COX-2, BSEP, Cav1.2).
  3. De-truncated temporal splits for DAT, 5-HT2A, hERG, and MAO-A (ChEMBL + >=2015 pulls).

Runs an explicit zero-regression A/B promotion gate before touching models/qsar_inhibitors.joblib.
Writes:
  - models/phase3_model_selection_report.json
  - benchmarks/results/phase3_model_and_data_gains.{png,svg}
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from rdkit import Chem  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.calibration import CalibratedClassifierCV  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.run_external_benchmarks import (  # noqa: E402
    DEFAULT_FDA_DDI_PATH,
    evaluate_fda_ddi_cohort,
    evaluate_tdc_target,
)
from core.admet_bridge import AdmetBridge  # noqa: E402
from core.chemistry import InvalidSmilesError, StandardizedCompound, standardize_smiles  # noqa: E402
from core.mixture_engine import MixtureEngine  # noqa: E402
from core.qsar import (  # noqa: E402
    DEFAULT_QSAR_METRICS_PATH,
    DEFAULT_QSAR_MODEL_PATH,
    QsarModelRegistry,
    bootstrap_binary_metrics_ci,
    build_candidate_pipelines,
    compute_descriptor_bounds,
    expected_calibration_error,
    featurize_compound,
    murcko_scaffold_smiles,
    nested_scaffold_cv_evaluate,
    select_optimal_threshold,
)
from scripts.curate_bowes_expansion import BOWES_TARGETS  # noqa: E402
from scripts.curate_phase3_sources import (  # noqa: E402
    DETRUNCATE_TARGETS,
    HARMONIZED_DIR,
    collect_phase3_forbidden_smiles,
)
from scripts.run_phase2_validation import (  # noqa: E402
    DEFAULT_BOWES_CACHE_DIR,
    DEFAULT_PIC50_CACHE_DIR,
    DEFAULT_QSAR_CACHE_DIR,
    _load_bowes_cls_dataset,
    _load_core_cls_dataset,
    _parse_year,
    _select_temporal_cutoff,
)
from scripts.train_pic50_models import collect_forbidden_smiles  # noqa: E402

REPORT_OUT = ROOT / "models" / "phase3_model_selection_report.json"
RESULTS_DIR = ROOT / "benchmarks" / "results"
COMBOS_PANEL_PATH = ROOT / "benchmarks" / "clinical_combinations_panel.json"
EXT_CACHE_DIR = Path("/tmp/admetify_external_benchmarks")
FOUR_FAMILIES = ("logistic_l2", "random_forest", "grad_boost", "mlp_relu")
COMPLEX_MARGIN = 0.01  # Non-linear family must beat logistic_l2 by >= 0.01 AUC
CYP_TARGETS = ("CYP1A2", "CYP2C19", "CYP2C9", "CYP2D6", "CYP3A4")
EXTRA_TARGETS = ("MAO-A", "5-HT2B", "hERG", "P-gp", "COX-1", "COX-2", "BSEP", "Cav1.2")


def _flat(std: StandardizedCompound) -> str:
    return Chem.MolToSmiles(std.mol, isomericSmiles=False, canonical=True)


def _eval_4_families_oof(
    X: np.ndarray,
    y: np.ndarray,
    scaffolds: list[str],
    *,
    n_splits: int = 5,
    n_bootstrap: int = 1000,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Evaluate all 4 model families on shared 5-fold scaffold splits + true nested 5x3."""
    groups = np.asarray(scaffolds)
    gkf = GroupKFold(n_splits=min(n_splits, len(set(scaffolds))))
    pool = build_candidate_pipelines(include_phase3=True)
    family_metrics: dict[str, dict[str, Any]] = {}

    for m_name in FOUR_FAMILIES:
        oof = np.full(len(y), np.nan, dtype=np.float64)
        for tr, te in gkf.split(X, y, groups=groups):
            y_tr = y[tr]
            min_c = min(int(np.sum(y_tr == 0)), int(np.sum(y_tr == 1)))
            base = clone(pool[m_name])
            if m_name == "random_forest":
                base.named_steps["clf"].set_params(n_jobs=-1)
            clf = CalibratedClassifierCV(base, method="sigmoid", cv=min(3, min_c)) if min_c >= 3 else base
            clf.fit(X[tr], y_tr)
            oof[te] = clf.predict_proba(X[te])[:, 1]
        valid = ~np.isnan(oof)
        ye, pe = y[valid], oof[valid]
        thr = select_optimal_threshold(ye, pe)
        preds = (pe >= thr).astype(np.int32)
        preds_fixed = (pe >= 0.50).astype(np.int32)
        cis = bootstrap_binary_metrics_ci(ye, pe, thr, preds=preds, n_bootstrap=n_bootstrap, seed=42)
        family_metrics[m_name] = {
            "roc_auc": round(float(roc_auc_score(ye, pe)), 4),
            "pr_auc": round(float(average_precision_score(ye, pe)), 4),
            "mcc": round(float(matthews_corrcoef(ye, preds)) if len(np.unique(preds)) > 1 else 0.0, 4),
            "fixed_050_mcc": round(float(matthews_corrcoef(ye, preds_fixed)) if len(np.unique(preds_fixed)) > 1 else 0.0, 4),
            "sensitivity": round(float(recall_score(ye, preds, pos_label=1, zero_division=0)), 4),
            "specificity": round(float(recall_score(ye, preds, pos_label=0, zero_division=0)), 4),
            "f1": round(float(f1_score(ye, preds, zero_division=0)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(ye, preds)), 4),
            "brier_score": round(float(brier_score_loss(ye, pe)), 4),
            "ece": expected_calibration_error(ye, pe),
            "optimal_threshold": round(float(thr), 3),
            **cis,
        }

    nested = nested_scaffold_cv_evaluate(
        X,
        y,
        scaffolds,
        outer_splits=5,
        inner_splits=3,
        candidate_names=FOUR_FAMILIES,
        complex_model_margin=COMPLEX_MARGIN,
        n_jobs=-1,
        n_bootstrap=n_bootstrap,
    )
    return family_metrics, nested


def _load_harmonized_cyp(sym: str) -> tuple[list[StandardizedCompound], np.ndarray, list[str], list[int | None]]:
    rows = json.loads((HARMONIZED_DIR / f"{sym}_harmonized.json").read_text(encoding="utf-8"))
    cmpds: list[StandardizedCompound] = []
    labels: list[int] = []
    scaffolds: list[str] = []
    years: list[int | None] = []
    for r in rows:
        try:
            std = standardize_smiles(r["smiles"])
        except InvalidSmilesError:
            continue
        cmpds.append(std)
        labels.append(int(r["label"]))
        scaffolds.append(str(r["scaffold"]))
        years.append(r.get("document_year"))
    return cmpds, np.asarray(labels, dtype=np.int32), scaffolds, years


def _eval_detruncated_temporal(sym: str, forbidden: set[str], bowes_syms: set[str], legacy_cls: dict[str, Any]) -> dict[str, Any]:
    cutoff_p = float(legacy_cls.get(sym, {}).get("active_pchembl_cutoff", 6.0))
    if sym in bowes_syms:
        cmpds_base, y_base, yrs_base = _load_bowes_cls_dataset(
            sym, DEFAULT_PIC50_CACHE_DIR, DEFAULT_BOWES_CACHE_DIR, forbidden, cutoff_p
        )
    else:
        cmpds_base, y_base, yrs_base = _load_core_cls_dataset(sym, DEFAULT_QSAR_CACHE_DIR, forbidden, cutoff_p)

    seen_act: dict[str, tuple[StandardizedCompound, list[int]]] = {}
    seen_ina: dict[str, tuple[StandardizedCompound, list[int]]] = {}
    for c, yi, yr in zip(cmpds_base, y_base, yrs_base):
        bucket = seen_act if yi == 1 else seen_ina
        bucket.setdefault(c.canonical_smiles, (c, []))
        if yr is not None:
            bucket[c.canonical_smiles][1].append(int(yr))

    recent_path = HARMONIZED_DIR / f"{sym}_chembl_recent2015.json"
    if recent_path.exists():
        rec = json.loads(recent_path.read_text(encoding="utf-8"))
        for r in rec["actives"]:
            smi = r.get("canonical_smiles")
            if not smi:
                continue
            try:
                std = standardize_smiles(smi)
            except InvalidSmilesError:
                continue
            if not std.applicability_domain.get("in_domain") or std.canonical_smiles in forbidden or _flat(std) in forbidden:
                continue
            seen_act.setdefault(std.canonical_smiles, (std, []))
            yr = _parse_year(r.get("document_year"))
            if yr is not None:
                seen_act[std.canonical_smiles][1].append(yr)
        for r in rec["inactives"]:
            smi = r.get("canonical_smiles")
            if not smi:
                continue
            try:
                std = standardize_smiles(smi)
            except InvalidSmilesError:
                continue
            if not std.applicability_domain.get("in_domain") or std.canonical_smiles in forbidden or _flat(std) in forbidden:
                continue
            seen_ina.setdefault(std.canonical_smiles, (std, []))
            yr = _parse_year(r.get("document_year"))
            if yr is not None:
                seen_ina[std.canonical_smiles][1].append(yr)

    amb = set(seen_act) & set(seen_ina)
    for smi in amb:
        seen_act.pop(smi, None)
        seen_ina.pop(smi, None)

    cmpds = [v[0] for v in seen_act.values()] + [v[0] for v in seen_ina.values()]
    y = np.asarray([1] * len(seen_act) + [0] * len(seen_ina), dtype=np.int32)
    yrs: list[int | None] = [min(v[1]) if v[1] else None for v in seen_act.values()] + [
        min(v[1]) if v[1] else None for v in seen_ina.values()
    ]
    scaffolds = [murcko_scaffold_smiles(c) for c in cmpds]
    X = np.vstack([featurize_compound(c) for c in cmpds]).astype(np.float32)

    cut, tr, te = _select_temporal_cutoff(yrs, y_cls=y, min_test_frac=0.15, max_test_frac=0.35, min_class_per_split=10)
    if cut is None:
        return {"status": "insufficient_temporal_balance", "n_total": len(cmpds)}

    scaf_tr = {scaffolds[i] for i in tr}
    novel_frac = float(np.mean([scaffolds[i] not in scaf_tr for i in te]))
    pool = build_candidate_pipelines(include_phase3=True)
    res_models: dict[str, Any] = {}
    for m_name in FOUR_FAMILIES:
        base = clone(pool[m_name])
        if m_name == "random_forest":
            base.named_steps["clf"].set_params(n_jobs=-1)
        clf = CalibratedClassifierCV(base, method="sigmoid", cv=3)
        clf.fit(X[tr], y[tr])
        probs = clf.predict_proba(X[te])[:, 1]
        auc = float(roc_auc_score(y[te], probs))
        pr = float(average_precision_score(y[te], probs))
        preds = (probs >= 0.5).astype(np.int32)
        mcc = float(matthews_corrcoef(y[te], preds)) if len(np.unique(preds)) > 1 else 0.0
        cis = bootstrap_binary_metrics_ci(y[te], probs, 0.5, preds=preds, n_bootstrap=500, seed=42)
        res_models[m_name] = {
            "roc_auc": round(auc, 4),
            "pr_auc": round(pr, 4),
            "fixed_050_mcc": round(mcc, 4),
            "roc_auc_ci95": cis["roc_auc_ci95"],
        }

    return {
        "status": "evaluated",
        "cutoff_year": int(cut),
        "n_train_pos": int(np.sum(y[tr] == 1)),
        "n_train_neg": int(np.sum(y[tr] == 0)),
        "n_test_pos": int(np.sum(y[te] == 1)),
        "n_test_neg": int(np.sum(y[te] == 0)),
        "novel_scaffold_fraction": round(novel_frac, 4),
        "models": res_models,
    }


def _eval_22_combos(qsar_reg: QsarModelRegistry) -> dict[str, Any]:
    regimens = json.loads(COMBOS_PANEL_PATH.read_text(encoding="utf-8"))["regimens"]
    eng = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False), qsar_registry=qsar_reg)
    y_t, s_m = [], []
    safe_crit = top1 = top2 = 0
    for reg in regimens:
        res = eng.evaluate(reg["compounds"])
        org = res["organs"]
        ranked = sorted(org.keys(), key=lambda o: (-org[o]["score"], o))
        top1 += int(ranked[0] in reg["expected_primary_organs"])
        top2 += int(bool(set(ranked[:2]) & set(reg["expected_primary_organs"])))
        mx = float(res["summary"]["max_organ_score"])
        if reg["clinical_tier"] == "safe_standard_of_care":
            y_t.append(0)
            s_m.append(mx)
            safe_crit += int(mx >= 0.75)
        elif reg["clinical_tier"] == "high_risk_contraindicated":
            y_t.append(1)
            s_m.append(mx)
    return {
        "roc_auc": round(float(roc_auc_score(y_t, s_m)), 4),
        "safe_false_critical": safe_crit,
        "top1_rate": round(top1 / len(regimens), 4),
        "top2_rate": round(top2 / len(regimens), 4),
    }


def _eval_fda_ddi_with_registry(qsar_reg: QsarModelRegistry) -> dict[str, Any]:
    payload = json.loads(DEFAULT_FDA_DDI_PATH.read_text(encoding="utf-8"))
    eng = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False), qsar_registry=qsar_reg)
    ys, scores = [], []
    for pair in payload["pairs"]:
        a, b = pair["drug_a"], pair["drug_b"]
        res = eng.evaluate([(a["name"], a["smiles"]), (b["name"], b["smiles"])])
        mx = max((float(m.get("severity_index", 0.5 * m.get("mean_affinity", 0.0))) for m in res["mixture_interactions"]), default=0.0)
        ys.append(int(pair["label"]))
        scores.append(mx)
    ya, sa = np.asarray(ys, dtype=np.int32), np.asarray(scores, dtype=np.float64)
    preds = (sa >= 0.01).astype(np.int32)
    return {
        "roc_auc": round(float(roc_auc_score(ya, sa)), 4),
        "mcc": round(float(matthews_corrcoef(ya, preds)) if len(np.unique(preds)) > 1 else 0.0, 4),
    }


def export_phase3_figure(report: dict[str, Any], out_svg: Path, out_png: Path) -> None:
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=180)

    # Panel A: 4-family scaffold CV AUC across evaluated targets
    targets_a = list(report["harmonized_cyp_benchmark"].keys()) + list(report["extra_targets_benchmark"].keys())
    x = np.arange(len(targets_a))
    w = 0.20
    palette = {
        "logistic_l2": ("#94A3B8", "Logistic L2"),
        "random_forest": ("#475569", "Random Forest"),
        "grad_boost": ("#0F766E", "Grad. Boosting"),
        "mlp_relu": ("#2563EB", "MLP (ReLU)"),
    }
    for idx, m_name in enumerate(FOUR_FAMILIES):
        vals = []
        for t in targets_a:
            src = report["harmonized_cyp_benchmark"].get(t) or report["extra_targets_benchmark"][t]
            vals.append(src["candidates"][m_name]["roc_auc"])
        col, lbl = palette[m_name]
        ax_a.bar(x + (idx - 1.5) * w, vals, width=w, color=col, label=lbl)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(targets_a, rotation=50, ha="right", fontsize=7.8)
    ax_a.set_ylim(0.60, 1.02)
    ax_a.set_ylabel("5-Fold Scaffold CV ROC-AUC")
    ax_a.set_title("A. 4-Family Model Selection (Nested Scaffold CV)", fontsize=11, fontweight="bold", pad=22)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=7.5, frameon=False)
    ax_a.grid(axis="y", color="#E2E8F0", lw=0.6)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    # Panel B: ChEMBL-only (Phase 2) vs Harmonized ChEMBL + PubChem Veith on 5 major CYPs
    cyps = list(CYP_TARGETS)
    xc = np.arange(len(cyps))
    wc = 0.34
    p2_aucs = [report["harmonized_cyp_benchmark"][s]["phase2_chembl_nested_auc"] for s in cyps]
    p3_aucs = [report["harmonized_cyp_benchmark"][s]["nested_cv"]["roc_auc"] for s in cyps]
    ax_b.bar(xc - wc / 2, p2_aucs, width=wc, color="#64748B", label="Phase 2: ChEMBL only")
    ax_b.bar(xc + wc / 2, p3_aucs, width=wc, color="#2563EB", label="Phase 3: ChEMBL + PubChem Veith")
    for xi, (a2, a3) in enumerate(zip(p2_aucs, p3_aucs)):
        delta = a3 - a2
        ax_b.text(xi + wc / 2, a3 + 0.008, f"{delta:+.3f}", ha="center", va="bottom", fontsize=7.6, color="#1E3A8A", fontweight="bold")
    ax_b.set_xticks(xc)
    ax_b.set_xticklabels(cyps, fontsize=9.0)
    ax_b.set_ylim(0.70, 1.03)
    ax_b.set_ylabel("Outer Nested Scaffold CV ROC-AUC")
    ax_b.set_title("B. Multi-Source Harmonization Gain (Zero FDA DDI Leakage)", fontsize=11, fontweight="bold", pad=22)
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8.0, frameon=False)
    ax_b.grid(axis="y", color="#E2E8F0", lw=0.6)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    fig.suptitle("ADMETify Phase 3 — 4-Family Model Selection & Multi-Source Harmonization", fontsize=12.8, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_svg, format="svg", bbox_inches="tight")
    fig.savefig(out_png, format="png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 3 4-family model selection & promotion gate.")
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--promote", action="store_true", help="Promote targets passing all zero-regression gates.")
    args = parser.parse_args()

    t0 = time.time()
    p2_cls = json.loads((ROOT / "models" / "phase2_validation_report.json").read_text(encoding="utf-8"))["classifiers"]["nested_scaffold_cv"]
    legacy_metrics = json.loads(DEFAULT_QSAR_METRICS_PATH.read_text(encoding="utf-8"))
    legacy_cls = legacy_metrics["enzymes"]
    forbidden_p3 = collect_phase3_forbidden_smiles()
    forbidden_106 = collect_forbidden_smiles()
    bowes_syms = {s["symbol"] for s in BOWES_TARGETS}

    print(f"=== ADMETify Phase 3 Model Selection (4 families, nested 5x3, forbidden={len(forbidden_p3)}) ===", flush=True)

    # 1. Harmonized CYPs (ChEMBL + PubChem Veith AID 1851)
    harm_res: dict[str, Any] = {}
    cand_fitted: dict[str, dict[str, Any]] = {}
    for sym in CYP_TARGETS:
        cmpds, y, scaffolds, _yrs = _load_harmonized_cyp(sym)
        X = np.vstack([featurize_compound(c) for c in cmpds]).astype(np.float32)
        cands, nested = _eval_4_families_oof(X, y, scaffolds, n_bootstrap=args.n_bootstrap)
        winner = max(
            FOUR_FAMILIES,
            key=lambda m: (
                cands[m]["roc_auc"] if m == "logistic_l2" else cands[m]["roc_auc"] - COMPLEX_MARGIN,
                -cands[m]["brier_score"],
                m,
            ),
        )
        p2_auc = float(p2_cls[sym]["roc_auc"])
        p2_mcc = float(p2_cls[sym]["mcc"])
        harm_res[sym] = {
            "source": "chembl_plus_pubchem_veith_aid1851",
            "n_total": int(len(y)),
            "n_actives": int(np.sum(y == 1)),
            "n_inactives": int(np.sum(y == 0)),
            "n_unique_scaffolds": len(set(scaffolds)),
            "phase2_chembl_nested_auc": p2_auc,
            "phase2_chembl_nested_mcc": p2_mcc,
            "delta_auc_vs_phase2": round(nested["roc_auc"] - p2_auc, 4),
            "delta_mcc_vs_phase2": round(nested["mcc"] - p2_mcc, 4),
            "winning_model": winner,
            "candidates": cands,
            "nested_cv": nested,
        }
        print(
            f"[CYP-H] {sym:8s} n={len(y):4d} | P2={p2_auc:.3f} -> P3={nested['roc_auc']:.3f} ({nested['roc_auc']-p2_auc:+.3f}) "
            f"| winner={winner:13s} | LR={cands['logistic_l2']['roc_auc']:.3f} RF={cands['random_forest']['roc_auc']:.3f} "
            f"GB={cands['grad_boost']['roc_auc']:.3f} MLP={cands['mlp_relu']['roc_auc']:.3f}",
            flush=True,
        )
        if nested["roc_auc"] >= p2_auc + 0.015 or nested["mcc"] >= p2_mcc + 0.04:
            pool = build_candidate_pipelines(include_phase3=True)
            base = clone(pool[winner])
            if winner == "random_forest":
                base.named_steps["clf"].set_params(n_jobs=-1)
            final_cal = CalibratedClassifierCV(base, method="sigmoid", cv=3).fit(X, y)
            cand_fitted[sym] = {
                "pipeline": final_cal,
                "model_type": winner,
                "calibration_method": "sigmoid",
                "active_pchembl_cutoff": float(legacy_cls[sym].get("active_pchembl_cutoff", 6.0)),
                "threshold": float(nested["mean_selected_threshold"]),
                "scaffold_cv_metrics": cands[winner],
                "n_actives": int(np.sum(y == 1)),
                "n_inactives": int(np.sum(y == 0)),
                "n_unique_scaffolds": len(set(scaffolds)),
                "target_chembl_id": legacy_cls[sym]["target_chembl_id"],
                "descriptor_bounds": compute_descriptor_bounds(cmpds),
                "train_fps_bin": [c.fingerprint.ToBinary() for c in cmpds],
                "data_source": "chembl_plus_pubchem_veith_aid1851",
            }

    # 2. Extra weak/flagship ChEMBL targets (4-family benchmark)
    extra_res: dict[str, Any] = {}
    for sym in EXTRA_TARGETS:
        cut_p = float(legacy_cls[sym].get("active_pchembl_cutoff", 6.0))
        if sym in bowes_syms:
            cmpds, y, _yrs = _load_bowes_cls_dataset(sym, DEFAULT_PIC50_CACHE_DIR, DEFAULT_BOWES_CACHE_DIR, forbidden_106, cut_p)
        else:
            cmpds, y, _yrs = _load_core_cls_dataset(sym, DEFAULT_QSAR_CACHE_DIR, forbidden_106, cut_p)
        scaffolds = [murcko_scaffold_smiles(c) for c in cmpds]
        X = np.vstack([featurize_compound(c) for c in cmpds]).astype(np.float32)
        cands, nested = _eval_4_families_oof(X, y, scaffolds, n_bootstrap=args.n_bootstrap)
        winner = max(
            FOUR_FAMILIES,
            key=lambda m: (
                cands[m]["roc_auc"] if m == "logistic_l2" else cands[m]["roc_auc"] - COMPLEX_MARGIN,
                -cands[m]["brier_score"],
                m,
            ),
        )
        p2_auc = float(p2_cls[sym]["roc_auc"])
        extra_res[sym] = {
            "source": "chembl",
            "n_total": int(len(y)),
            "phase2_nested_auc": p2_auc,
            "delta_auc_vs_phase2": round(nested["roc_auc"] - p2_auc, 4),
            "winning_model": winner,
            "candidates": cands,
            "nested_cv": nested,
        }
        print(
            f"[EXTRA] {sym:8s} n={len(y):4d} | P2={p2_auc:.3f} -> P3={nested['roc_auc']:.3f} ({nested['roc_auc']-p2_auc:+.3f}) "
            f"| winner={winner:13s} | LR={cands['logistic_l2']['roc_auc']:.3f} RF={cands['random_forest']['roc_auc']:.3f} "
            f"GB={cands['grad_boost']['roc_auc']:.3f} MLP={cands['mlp_relu']['roc_auc']:.3f}",
            flush=True,
        )

    # 3. De-truncated temporal splits
    detr_res: dict[str, Any] = {}
    for sym in DETRUNCATE_TARGETS:
        d = _eval_detruncated_temporal(sym, forbidden_106, bowes_syms, legacy_cls)
        detr_res[sym] = d
        if d["status"] == "evaluated":
            print(
                f"[TEMP+] {sym:8s} cut={d['cutoff_year']} tr={d['n_train_pos']}/{d['n_train_neg']} "
                f"te={d['n_test_pos']}/{d['n_test_neg']} | LR={d['models']['logistic_l2']['roc_auc']:.3f} "
                f"RF={d['models']['random_forest']['roc_auc']:.3f} GB={d['models']['grad_boost']['roc_auc']:.3f} "
                f"MLP={d['models']['mlp_relu']['roc_auc']:.3f}",
                flush=True,
            )

    # 4. Principled Zero-Regression Promotion Gate
    base_bundle = joblib.load(DEFAULT_QSAR_MODEL_PATH)
    base_reg = QsarModelRegistry(models=dict(base_bundle["models"]), metadata=dict(base_bundle.get("metadata", {})))
    base_combos = _eval_22_combos(base_reg)
    base_fda = _eval_fda_ddi_with_registry(base_reg)
    print(f"[GATE] Baseline: 22-combo={base_combos} | FDA_DDI={base_fda}", flush=True)

    gate_results: dict[str, Any] = {}
    promoted: list[str] = []
    working_models = dict(base_bundle["models"])
    for sym, entry in cand_fitted.items():
        trial = dict(working_models)
        trial[sym] = entry
        tr_reg = QsarModelRegistry(models=trial, metadata={"trial": sym})
        cm = _eval_22_combos(tr_reg)
        fd = _eval_fda_ddi_with_registry(tr_reg)
        passed = (
            cm["roc_auc"] >= base_combos["roc_auc"]
            and cm["safe_false_critical"] == 0
            and cm["top1_rate"] >= base_combos["top1_rate"]
            and fd["roc_auc"] >= base_fda["roc_auc"]
            and fd["mcc"] >= base_fda["mcc"]
        )
        gate_results[sym] = {
            "candidate_model": entry["model_type"],
            "combos": cm,
            "fda_ddi": fd,
            "passed_zero_regression_gate": passed,
        }
        print(f"[GATE] Try +{sym:8s} ({entry['model_type']}): 22={cm} | FDA={fd} -> {'PROMOTE' if passed else 'HOLD'}", flush=True)
        if passed and args.promote:
            working_models[sym] = entry
            promoted.append(sym)
            legacy_cls[sym]["panel_tier"] = "harmonized_chembl_pubchem_veith"
            legacy_cls[sym]["n_actives"] = entry["n_actives"]
            legacy_cls[sym]["n_inactives"] = entry["n_inactives"]
            legacy_cls[sym]["n_unique_scaffolds"] = entry["n_unique_scaffolds"]
            legacy_cls[sym]["winning_model"] = entry["model_type"]
            legacy_cls[sym]["candidates"] = harm_res[sym]["candidates"]

    if promoted and args.promote:
        new_reg = QsarModelRegistry(models=working_models, metadata=base_bundle.get("metadata", {}))
        saved_p = new_reg.save(DEFAULT_QSAR_MODEL_PATH)
        trained_winners = [
            info["candidates"][info["winning_model"]]
            for info in legacy_cls.values()
            if info.get("status") == "trained"
        ]
        legacy_metrics["summary"]["mean_scaffold_cv_roc_auc"] = round(float(np.mean([m["roc_auc"] for m in trained_winners])), 4)
        legacy_metrics["summary"]["mean_brier_score"] = round(float(np.mean([m["brier_score"] for m in trained_winners])), 4)
        legacy_metrics["summary"]["mean_ece"] = round(float(np.mean([m["ece"] for m in trained_winners])), 4)
        legacy_metrics["summary"]["mean_nested_mcc"] = round(float(np.mean([m["mcc"] for m in trained_winners])), 4)
        legacy_metrics["summary"]["bundle_size_mb"] = round(saved_p.stat().st_size / (1024 * 1024), 3)
        DEFAULT_QSAR_METRICS_PATH.write_text(json.dumps(legacy_metrics, indent=2) + "\n", encoding="utf-8")
        print(f"Promoted {promoted} -> {saved_p} ({legacy_metrics['summary']['bundle_size_mb']:.2f} MB)", flush=True)

    report = {
        "protocol": {
            "model_families": list(FOUR_FAMILIES),
            "validation": "Outer 5-fold x inner 3-fold Bemis-Murcko scaffold GroupKFold",
            "complex_model_auc_margin": COMPLEX_MARGIN,
            "zero_leakage_forbidden_count": len(forbidden_p3),
            "runtime_seconds": round(time.time() - t0, 2),
        },
        "harmonized_cyp_benchmark": harm_res,
        "extra_targets_benchmark": extra_res,
        "detruncated_temporal_validation": detr_res,
        "promotion_gate": {
            "baseline_combos": base_combos,
            "baseline_fda_ddi": base_fda,
            "candidates_tested": gate_results,
            "promoted_targets": promoted,
        },
    }
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    export_phase3_figure(
        report,
        out_svg=RESULTS_DIR / "phase3_model_and_data_gains.svg",
        out_png=RESULTS_DIR / "phase3_model_and_data_gains.png",
    )
    print(f"Saved Phase 3 report -> {REPORT_OUT} (elapsed={report['protocol']['runtime_seconds']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
