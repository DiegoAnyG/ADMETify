#!/usr/bin/env python3
"""Systematic sensitivity analysis of ADMETify heuristic engine constants.

Sweeps:
  1. Phase II saturation Km (default 1000.0 mg)
  2. Probabilistic union noise floor tau (default 0.10)
  3. Dosed mixture occupancy convergence floor theta (default 0.10)
  4. Physiological vulnerability multiplier deviation scale (default 1.0x)
  5. Right-censored pIC50 anchor value vs left-censored Tobit L2 (6 heavy-censored targets)

Writes:
  - benchmarks/results/sensitivity_analysis.json
  - benchmarks/results/sensitivity_analysis.{png,svg}
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import matthews_corrcoef, roc_auc_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import core.metabolism as metabolism_mod  # noqa: E402
import core.mixture_engine as mixture_mod  # noqa: E402
from core.admet_bridge import AdmetBridge  # noqa: E402
from core.physiology import PHYSIOLOGICAL_STATES, PhysiologicalStateProfile  # noqa: E402
from core.qsar import featurize_compound, murcko_scaffold_smiles  # noqa: E402
from scripts.run_phase2_validation import (  # noqa: E402
    DEFAULT_PIC50_CACHE_DIR,
    _build_reg_pipe,
    _fit_tobit_inner_alpha,
    _load_pic50_censored_dataset,
    _score_regression_predictions,
)
from scripts.train_pic50_models import collect_forbidden_smiles  # noqa: E402

PANEL_PATH = ROOT / "benchmarks" / "clinical_combinations_panel.json"
FDA_DDI_PATH = ROOT / "benchmarks" / "external_fda_ddi.json"
RESULTS_DIR = ROOT / "benchmarks" / "results"
OUT_JSON = RESULTS_DIR / "sensitivity_analysis.json"


def _eval_22_combos(engine: mixture_mod.MixtureEngine, regimens: list[dict[str, Any]]) -> dict[str, Any]:
    y_true: list[int] = []
    s_max: list[float] = []
    safe_crit = 0
    safe_total = 0
    top1_hits = 0
    top2_hits = 0
    unlikely_ge_50 = 0
    ddi_safe: list[int] = []
    ddi_contra: list[int] = []

    for reg in regimens:
        res = engine.evaluate(reg["compounds"])
        organs = res["organs"]
        ranked = sorted(organs.keys(), key=lambda oid: (-organs[oid]["score"], oid))
        if ranked[0] in reg["expected_primary_organs"]:
            top1_hits += 1
        if set(ranked[:2]) & set(reg["expected_primary_organs"]):
            top2_hits += 1
        for oid in reg["clinically_unlikely_organs"]:
            if float(organs[oid]["score"]) >= 0.50:
                unlikely_ge_50 += 1

        max_s = float(res["summary"]["max_organ_score"])
        n_ddi = len(res["mixture_interactions"])
        tier = reg["clinical_tier"]
        if tier == "safe_standard_of_care":
            safe_total += 1
            y_true.append(0)
            s_max.append(max_s)
            ddi_safe.append(n_ddi)
            if max_s >= 0.75:
                safe_crit += 1
        elif tier == "high_risk_contraindicated":
            y_true.append(1)
            s_max.append(max_s)
            ddi_contra.append(n_ddi)

    return {
        "roc_auc": round(float(roc_auc_score(y_true, s_max)), 4),
        "safe_false_critical_count": safe_crit,
        "safe_total": safe_total,
        "expected_top1_rate": round(top1_hits / len(regimens), 4),
        "expected_top2_rate": round(top2_hits / len(regimens), 4),
        "unlikely_organ_ge_050_count": unlikely_ge_50,
        "mean_ddi_safe": round(float(np.mean(ddi_safe)), 2) if ddi_safe else 0.0,
        "mean_ddi_contra": round(float(np.mean(ddi_contra)), 2) if ddi_contra else 0.0,
    }


def _eval_fda_ddi_quick(engine: mixture_mod.MixtureEngine, pairs: list[dict[str, Any]]) -> dict[str, float]:
    ys: list[int] = []
    scores: list[float] = []
    for pair in pairs:
        a, b = pair["drug_a"], pair["drug_b"]
        res = engine.evaluate([(a["name"], a["smiles"]), (b["name"], b["smiles"])])
        mx = max(
            (float(m.get("severity_index", 0.5 * m.get("mean_affinity", 0.0))) for m in res["mixture_interactions"]),
            default=0.0,
        )
        ys.append(int(pair["label"]))
        scores.append(mx)
    y_arr = np.asarray(ys, dtype=np.int32)
    s_arr = np.asarray(scores, dtype=np.float64)
    preds = (s_arr >= 0.01).astype(np.int32)
    return {
        "roc_auc": round(float(roc_auc_score(y_arr, s_arr)), 4),
        "mcc": round(float(matthews_corrcoef(y_arr, preds)) if len(np.unique(preds)) > 1 else 0.0, 4),
    }


def sweep_phase2_km(engine: mixture_mod.MixtureEngine, regimens: list[dict[str, Any]]) -> dict[str, Any]:
    grid = [250.0, 500.0, 1000.0, 2000.0, 4000.0]
    orig = metabolism_mod.PHASE2_SATURATION_KM_MG
    rows: list[dict[str, Any]] = []
    try:
        for km in grid:
            metabolism_mod.PHASE2_SATURATION_KM_MG = km
            cm = _eval_22_combos(engine, regimens)
            apap_500 = engine.evaluate([{"name": "APAP", "smiles": "CC(=O)Nc1ccc(O)cc1", "dose_mg": 500.0, "route": "oral"}])
            apap_10g = engine.evaluate([{"name": "APAP", "smiles": "CC(=O)Nc1ccc(O)cc1", "dose_mg": 10000.0, "route": "oral"}])
            l500 = float(apap_500["organs"]["organ-liver"]["score"])
            l10g = float(apap_10g["organs"]["organ-liver"]["score"])
            rows.append(
                {
                    "km_mg": km,
                    "is_default": km == orig,
                    **cm,
                    "apap_500mg_liver": round(l500, 4),
                    "apap_10g_liver": round(l10g, 4),
                    "apap_dose_delta": round(l10g - l500, 4),
                }
            )
            print(f"[Km={km:6.0f}] AUC={cm['roc_auc']:.4f} SafeCrit={cm['safe_false_critical_count']} APAP_d={l10g - l500:+.4f}", flush=True)
    finally:
        metabolism_mod.PHASE2_SATURATION_KM_MG = orig
    return {"default": orig, "grid": grid, "results": rows}


def sweep_noise_floor_tau(engine: mixture_mod.MixtureEngine, regimens: list[dict[str, Any]]) -> dict[str, Any]:
    grid = [0.00, 0.05, 0.10, 0.15, 0.20]
    orig = mixture_mod.NOISE_FLOOR_CONTRIBUTION
    rows: list[dict[str, Any]] = []
    try:
        for tau in grid:
            mixture_mod.NOISE_FLOOR_CONTRIBUTION = tau
            cm = _eval_22_combos(engine, regimens)
            rows.append({"tau": tau, "is_default": tau == orig, **cm})
            print(
                f"[tau={tau:.2f}] AUC={cm['roc_auc']:.4f} SafeCrit={cm['safe_false_critical_count']} "
                f"Unlikely>=0.50={cm['unlikely_organ_ge_050_count']} Top2={cm['expected_top2_rate']:.3f}",
                flush=True,
            )
    finally:
        mixture_mod.NOISE_FLOOR_CONTRIBUTION = orig
    return {"default": orig, "grid": grid, "results": rows}


def sweep_ddi_theta(
    engine: mixture_mod.MixtureEngine,
    regimens: list[dict[str, Any]],
    fda_pairs: list[dict[str, Any]],
) -> dict[str, Any]:
    grid = [0.00, 0.05, 0.10, 0.15, 0.20]
    orig = mixture_mod.MIN_MIXTURE_OCCUPANCY_THRESHOLD
    rows: list[dict[str, Any]] = []
    try:
        for theta in grid:
            mixture_mod.MIN_MIXTURE_OCCUPANCY_THRESHOLD = theta
            cm = _eval_22_combos(engine, regimens)
            fda = _eval_fda_ddi_quick(engine, fda_pairs)
            rows.append({"theta": theta, "is_default": theta == orig, **cm, "fda_ddi": fda})
            print(
                f"[theta={theta:.2f}] 22AUC={cm['roc_auc']:.4f} SafeCrit={cm['safe_false_critical_count']} "
                f"DDI_safe={cm['mean_ddi_safe']:.2f} FDA_AUC={fda['roc_auc']:.4f} MCC={fda['mcc']:.4f}",
                flush=True,
            )
    finally:
        mixture_mod.MIN_MIXTURE_OCCUPANCY_THRESHOLD = orig
    return {"default": orig, "grid": grid, "results": rows}


def sweep_physiological_multipliers(engine: mixture_mod.MixtureEngine) -> dict[str, Any]:
    """Scale deviation (mult - 1.0) of all physiological vulnerability multipliers by s in [0..2]."""
    grid = [0.0, 0.5, 1.0, 1.5, 2.0]
    orig_profiles = dict(PHYSIOLOGICAL_STATES)
    rows: list[dict[str, Any]] = []

    valdecoxib = [{"name": "Valdecoxib", "smiles": "Cc1onc(-c2ccccc2)c1-c1ccc(S(N)(=O)=O)cc1", "dose_mg": 20.0, "route": "oral"}]
    apap_4g = [{"name": "Acetaminophen", "smiles": "CC(=O)Nc1ccc(O)cc1", "dose_mg": 4000.0, "route": "oral"}]
    ibu_800 = [{"name": "Ibuprofen", "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "dose_mg": 800.0, "route": "oral"}]

    v_base = engine.evaluate(valdecoxib, physiological_state="healthy_basal")["organs"]
    a_base = engine.evaluate(apap_4g, physiological_state="healthy_basal")["organs"]
    i_base = engine.evaluate(ibu_800, physiological_state="healthy_basal")["organs"]

    try:
        for scale in grid:
            for sid in ("acute_inflammation", "hepatic_impairment", "renal_impairment"):
                base_p = orig_profiles[sid]
                new_clear = {k: 1.0 + scale * (v - 1.0) for k, v in base_p.clearance_vulnerability_multipliers.items()}
                new_org = {k: 1.0 + scale * (v - 1.0) for k, v in base_p.organ_risk_multipliers.items()}
                new_adme = {k: 1.0 + scale * (v - 1.0) for k, v in base_p.adme_gate_multipliers.items()}
                PHYSIOLOGICAL_STATES[sid] = PhysiologicalStateProfile(
                    state_id=base_p.state_id,
                    label=base_p.label,
                    description=base_p.description,
                    organ_weight_floors=base_p.organ_weight_floors,
                    organ_risk_multipliers=new_org,
                    clearance_vulnerability_multipliers=new_clear,
                    phase2_capacity_scale=base_p.phase2_capacity_scale,
                    adme_gate_multipliers=new_adme,
                    literature_references=base_p.literature_references,
                    data_status=base_p.data_status,
                )
            v_inf = engine.evaluate(valdecoxib, physiological_state="acute_inflammation")["organs"]
            a_hep = engine.evaluate(apap_4g, physiological_state="hepatic_impairment")["organs"]
            i_ren = engine.evaluate(ibu_800, physiological_state="renal_impairment")["organs"]
            row = {
                "scale": scale,
                "is_default": scale == 1.0,
                "valdecoxib_heart_delta": round(float(v_inf["organ-heart"]["score"] - v_base["organ-heart"]["score"]), 4),
                "valdecoxib_kidney_delta": round(float(v_inf["organ-kidney"]["score"] - v_base["organ-kidney"]["score"]), 4),
                "apap_4g_liver_delta": round(float(a_hep["organ-liver"]["score"] - a_base["organ-liver"]["score"]), 4),
                "ibuprofen_800_kidney_delta": round(float(i_ren["organ-kidney"]["score"] - i_base["organ-kidney"]["score"]), 4),
            }
            rows.append(row)
            print(
                f"[phys_scale={scale:.1f}] ValdH={row['valdecoxib_heart_delta']:+.3f} "
                f"ValdK={row['valdecoxib_kidney_delta']:+.3f} APAP_L={row['apap_4g_liver_delta']:+.3f} "
                f"Ibu_K={row['ibuprofen_800_kidney_delta']:+.3f}",
                flush=True,
            )
    finally:
        PHYSIOLOGICAL_STATES.clear()
        PHYSIOLOGICAL_STATES.update(orig_profiles)
    return {"default": 1.0, "grid": grid, "results": rows}


def sweep_pic50_anchor(pic50_cache: Path = DEFAULT_PIC50_CACHE_DIR) -> dict[str, Any]:
    """Sweep right-censored pIC50 anchor [3.8, 4.0, 4.3, 4.5] vs Tobit L2 on 6 censored targets."""
    targets = ["BSEP", "MRP2", "CYP2E1", "COX-1", "CYP2C19", "CYP3A4"]
    anchors = [3.8, 4.0, 4.3, 4.5]
    forbidden = collect_forbidden_smiles()
    per_target: dict[str, dict[str, Any]] = {}

    for sym in targets:
        cmpds, _y_anc, y_tob, is_cens, _yrs = _load_pic50_censored_dataset(sym, pic50_cache, forbidden)
        scaffolds = [murcko_scaffold_smiles(c) for c in cmpds]
        g_arr = np.asarray(scaffolds)
        X = np.vstack([featurize_compound(c) for c in cmpds]).astype(np.float32)
        gkf = GroupKFold(n_splits=min(5, len(set(scaffolds))))

        t_res: dict[str, Any] = {}
        for anc in anchors:
            y_cur = np.where(is_cens, anc, y_tob)
            oof = np.zeros(len(y_cur), dtype=np.float64)
            for tr_idx, te_idx in gkf.split(X, y_cur, groups=g_arr):
                p_r = _build_reg_pipe("ridge", alpha=15.0)
                p_r.fit(X[tr_idx], y_cur[tr_idx])
                oof[te_idx] = p_r.predict(X[te_idx])
            sc = _score_regression_predictions(y_cur, y_tob, is_cens, oof, n_bootstrap=200)
            t_res[f"anchor_{anc:.1f}"] = {
                "exact_rmse": sc["exact_rmse"],
                "exact_r2": sc["exact_r2"],
                "exact_spearman": sc["exact_spearman"],
                "harrell_c_index": sc["harrell_c_index"],
                "violation_rate": sc["censoring_violations"]["violation_rate"],
            }

        oof_tob = np.zeros(len(y_tob), dtype=np.float64)
        for tr_idx, te_idx in gkf.split(X, y_tob, groups=g_arr):
            _a, p_t = _fit_tobit_inner_alpha(X[tr_idx], y_tob[tr_idx], is_cens[tr_idx], g_arr[tr_idx])
            oof_tob[te_idx] = p_t.predict(X[te_idx])
        sc_t = _score_regression_predictions(np.where(is_cens, 4.3, y_tob), y_tob, is_cens, oof_tob, n_bootstrap=200)
        t_res["tobit_l2"] = {
            "exact_rmse": sc_t["exact_rmse"],
            "exact_r2": sc_t["exact_r2"],
            "exact_spearman": sc_t["exact_spearman"],
            "harrell_c_index": sc_t["harrell_c_index"],
            "violation_rate": sc_t["censoring_violations"]["violation_rate"],
        }
        per_target[sym] = t_res
        print(
            f"[anchor {sym:7s}] ExRMSE 4.3={t_res['anchor_4.3']['exact_rmse']} vs Tobit={t_res['tobit_l2']['exact_rmse']} | "
            f"C-idx 4.3={t_res['anchor_4.3']['harrell_c_index']:.3f} vs Tobit={t_res['tobit_l2']['harrell_c_index']:.3f}",
            flush=True,
        )

    return {"targets": targets, "anchors": anchors, "default_anchor": 4.3, "per_target": per_target}


def export_sensitivity_figure(data: dict[str, Any], out_svg: Path, out_png: Path) -> None:
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6), dpi=180)

    # Panel A: Phase II Km
    ax = axes[0, 0]
    rows = data["phase2_km"]["results"]
    xs = [r["km_mg"] for r in rows]
    ax.plot(xs, [r["roc_auc"] for r in rows], marker="o", color="#1E293B", lw=2.0, label="22-combo ROC-AUC")
    ax.plot(xs, [r["apap_dose_delta"] for r in rows], marker="s", color="#2563EB", lw=2.0, label="APAP 10g−500mg Liver Δ")
    ax.axvline(1000.0, color="#64748B", ls="--", lw=1.0, label="Default (1000 mg)")
    ax.set_xscale("log")
    ax.set_xticks([250, 500, 1000, 2000, 4000])
    ax.set_xticklabels(["250", "500", "1000", "2000", "4000"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("Phase II Saturation $K_m$ (mg, log scale)")
    ax.set_ylabel("Metric Value")
    ax.set_title("A. Phase II Saturation $K_m$ Sensitivity", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.0, loc="best")
    ax.grid(color="#E2E8F0", lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Noise floor tau
    ax = axes[0, 1]
    rows = data["noise_floor_tau"]["results"]
    xs = [r["tau"] for r in rows]
    ax.plot(xs, [r["roc_auc"] for r in rows], marker="o", color="#1E293B", lw=2.0, label="22-combo ROC-AUC")
    ax.plot(xs, [r["expected_top2_rate"] for r in rows], marker="^", color="#2563EB", lw=2.0, label="Primary Organ Top-2 Rate")
    ax.axvline(0.10, color="#64748B", ls="--", lw=1.0, label="Default (0.10)")
    ax2 = ax.twinx()
    ax2.plot(xs, [r["unlikely_organ_ge_050_count"] for r in rows], marker="d", color="#B91C1C", ls=":", lw=1.8, label="Unlikely Organs ≥0.50")
    ax2.set_ylabel("Unlikely Organs ≥0.50 (count)", color="#B91C1C", fontsize=9)
    ax.set_xlabel("Probabilistic Union Noise Floor $\\tau$")
    ax.set_ylabel("AUC / Top-2 Rate")
    ax.set_ylim(0.50, 1.05)
    ax.set_title("B. Noise Floor $\\tau$ Sensitivity", fontsize=11, fontweight="bold")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.6, loc="lower left")
    ax.grid(color="#E2E8F0", lw=0.6)
    ax.spines["top"].set_visible(False)

    # Panel C: DDI convergence floor theta
    ax = axes[1, 0]
    rows = data["ddi_theta"]["results"]
    xs = [r["theta"] for r in rows]
    ax.plot(xs, [r["roc_auc"] for r in rows], marker="o", color="#1E293B", lw=2.0, label="22-combo ROC-AUC")
    ax.plot(xs, [r["fda_ddi"]["roc_auc"] for r in rows], marker="s", color="#2563EB", lw=2.0, label="FDA 60-pair DDI AUC")
    ax.plot(xs, [r["fda_ddi"]["mcc"] for r in rows], marker="^", color="#0F766E", lw=1.8, label="FDA 60-pair DDI MCC")
    ax.axvline(0.10, color="#64748B", ls="--", lw=1.0, label="Default (0.10)")
    ax.set_xlabel("Dosed Mixture Convergence Floor $\\theta$")
    ax.set_ylabel("Metric Value")
    ax.set_ylim(0.75, 1.03)
    ax.set_title("C. DDI Convergence Floor $\\theta$ Sensitivity", fontsize=11, fontweight="bold")
    ax.legend(fontsize=7.8, loc="lower left")
    ax.grid(color="#E2E8F0", lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel D: Right-censored pIC50 anchor vs Tobit (mean Exact RMSE & Harrell C-index)
    ax = axes[1, 1]
    pt = data["pic50_anchor"]["per_target"]
    labels = [f"{a:.1f}" for a in data["pic50_anchor"]["anchors"]] + ["Tobit"]
    keys = [f"anchor_{a:.1f}" for a in data["pic50_anchor"]["anchors"]] + ["tobit_l2"]
    mean_ex_rmse = [float(np.mean([pt[t][k]["exact_rmse"] for t in pt])) for k in keys]
    mean_cidx = [float(np.mean([pt[t][k]["harrell_c_index"] for t in pt])) for k in keys]
    xp = np.arange(len(labels))
    w = 0.36
    ax.bar(xp - w / 2, mean_ex_rmse, width=w, color="#475569", label="Mean Exact RMSE (↓ better)")
    ax.bar(xp + w / 2, mean_cidx, width=w, color="#2563EB", label="Mean Harrell C-index (↑ better)")
    ax.set_xticks(xp)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.50, 1.00)
    ax.set_xlabel("Right-Censored Inactive Treatment (pIC50 Anchor vs. Tobit L2)")
    ax.set_ylabel("Metric Value (6 Censored Targets)")
    ax.set_title("D. Censored pIC50 Anchor vs. Tobit L2", fontsize=11, fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper left")
    ax.grid(axis="y", color="#E2E8F0", lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle(
        "ADMETify Phase 2 — Heuristic Engine Constant Sensitivity Analysis",
        fontsize=13.0,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_svg, format="svg", bbox_inches="tight")
    fig.savefig(out_png, format="png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    t0 = time.time()
    regimens = json.loads(PANEL_PATH.read_text(encoding="utf-8"))["regimens"]
    fda_pairs = json.loads(FDA_DDI_PATH.read_text(encoding="utf-8"))["pairs"]
    engine = mixture_mod.MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False))

    print("=== ADMETify Phase 2 Heuristic Sensitivity Analysis ===", flush=True)
    res_km = sweep_phase2_km(engine, regimens)
    res_tau = sweep_noise_floor_tau(engine, regimens)
    res_theta = sweep_ddi_theta(engine, regimens, fda_pairs)
    res_phys = sweep_physiological_multipliers(engine)
    res_anchor = sweep_pic50_anchor()

    payload = {
        "runtime_seconds": round(time.time() - t0, 2),
        "phase2_km": res_km,
        "noise_floor_tau": res_tau,
        "ddi_theta": res_theta,
        "physiological_multiplier_scale": res_phys,
        "pic50_anchor": res_anchor,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    export_sensitivity_figure(
        payload,
        out_svg=RESULTS_DIR / "sensitivity_analysis.svg",
        out_png=RESULTS_DIR / "sensitivity_analysis.png",
    )
    print(f"Saved sensitivity analysis -> {OUT_JSON} (elapsed={payload['runtime_seconds']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
