#!/usr/bin/env python3
"""Generate 4 minimalist, publication-grade vector figures for ADMETify v2.2.0.

Visual discipline (/no-ai-slop, Tufte-inspired monochrome + single accent):
  - White canvas, top/right spines removed, thin hairlines only where needed.
  - Palette: charcoal (#1E293B), slate (#64748B / #94A3B8), muted teal (#0F766E)
    for ADMETify, muted rust (#B45309) strictly for negative deltas / caution.
  - Zero drop shadows, zero gradient fills, zero rainbow cards.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "notes" / "figures_v22"

CHARCOAL = "#1E293B"
SLATE_DARK = "#475569"
SLATE = "#64748B"
SLATE_LIGHT = "#94A3B8"
GRID = "#E2E8F0"
TEAL = "#0F766E"
RUST = "#B45309"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.edgecolor": SLATE_DARK,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.facecolor": "#FFFFFF",
            "figure.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "xtick.color": CHARCOAL,
            "ytick.color": CHARCOAL,
            "text.color": CHARCOAL,
            "legend.frameon": False,
        }
    )


def _load(rel: str) -> dict[str, Any]:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def make_fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(10.2, 2.75))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 27)
    ax.axis("off")

    stages = [
        (
            "01",
            "Standardization &\nAD Gating",
            [
                "RDKit desalt & neutralize",
                "Organic alphabet, MW ≤ 1200",
                "ECFP4 (2048b) + 10 desc.",
                "Chiral center audit",
                "3-tier s_max decay (0.20/0.45)",
            ],
        ),
        (
            "02",
            "74 Zero-Leakage Models\n& Mechanistic Rules",
            [
                "33 calibrated QSAR cls.",
                "34 pIC50 reg. (60,965 pairs)",
                "3 Layer B (AMES, LD50, ClinTox)",
                "4 Layer C ADME (TDC)",
                "12 Ph. I · 6 Ph. II · 17 SMARTS",
            ],
        ),
        (
            "03",
            "IVIVE Exposure &\nMixture DDI Synthesis",
            [
                "pH 7.4 f_u,p, V_d,ss, P_BBB",
                "C_max,u · I_in,max,u · I_gut,u",
                "Occupancy θ (30× hERG margin)",
                "4 physiological organ states",
                "DDI floor θ ≥ 0.10 · τ = 0.10",
            ],
        ),
        (
            "04",
            "Dual-Parity Output &\nAudit Trail",
            [
                "Python CLI ≡ WASM Worker",
                "20.22 MiB zero-upload bundle",
                "6-organ profile + 90% CI/PI",
                "SHA-256 .ify session manifest",
                "RCSB PDB target previews",
            ],
        ),
    ]

    x_starts = [2.0, 26.8, 51.6, 76.4]
    box_w = 21.6
    box_h = 20.5
    y0 = 4.2

    for idx, (num, title, lines) in enumerate(stages):
        x = x_starts[idx]
        # Clean white rectangle with single hairline border and thin top rule
        rect = FancyBboxPatch(
            (x, y0),
            box_w,
            box_h,
            boxstyle="round,pad=0.25,rounding_size=0.6",
            facecolor="#FFFFFF",
            edgecolor=CHARCOAL,
            linewidth=0.85,
        )
        ax.add_patch(rect)
        # Thin accent top rule (monochrome except stage 04/02 subtle teal indicator)
        ax.plot([x + 0.4, x + box_w - 0.4], [y0 + box_h, y0 + box_h], color=TEAL, linewidth=2.2)

        ax.text(x + 1.2, y0 + box_h - 1.5, num, fontsize=7.5, fontweight="bold", color=TEAL, va="top")
        ax.text(
            x + 1.2,
            y0 + box_h - 3.9,
            title,
            fontsize=8.3,
            fontweight="bold",
            color=CHARCOAL,
            va="top",
            linespacing=1.18,
        )
        ax.plot([x + 1.2, x + box_w - 1.2], [y0 + box_h - 8.3, y0 + box_h - 8.3], color=GRID, linewidth=0.8)

        for li, line in enumerate(lines):
            ax.text(
                x + 1.2,
                y0 + box_h - 9.8 - li * 2.1,
                f"– {line}",
                fontsize=6.9,
                color=SLATE_DARK,
                va="top",
            )

        if idx < 3:
            arr = FancyArrowPatch(
                (x + box_w + 0.35, y0 + box_h / 2),
                (x_starts[idx + 1] - 0.35, y0 + box_h / 2),
                arrowstyle="-|>,head_length=4.5,head_width=2.6",
                color=CHARCOAL,
                linewidth=0.95,
            )
            ax.add_patch(arr)

    # Bottom parity baseline note (no box, plain caption strip)
    ax.text(
        50,
        1.5,
        "138 forbidden benchmark SMILES excluded prior to training  ·  Nested 5×3 Bemis–Murcko scaffold CV  ·  108/108 automated parity & unit tests passing",
        ha="center",
        va="center",
        fontsize=7.2,
        color=SLATE,
    )

    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    fig.savefig(OUT_DIR / "fig1_architecture.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig1_architecture.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2_validation_and_calibration() -> None:
    p2 = _load("models/phase2_validation_report.json")
    combos = _load("benchmarks/results/clinical_combinations_audit.json")
    sens = _load("benchmarks/results/sensitivity_analysis.json")

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.65), gridspec_kw={"width_ratios": [1.1, 1.05, 1.05]})

    # Panel A: Left-censored Tobit L2 vs anchored baselines (34 targets)
    ax = axes[0]
    p2r = p2["summary"]["pic50_regressors"]
    methods = ["Anchored RF\n(pIC50=4.3)", "Anchored Ridge\n(pIC50=4.3)", "Tobit L2\n(left-censored)"]
    mkeys = ["rf_regressor", "ridge", "tobit_l2"]
    y = np.arange(len(methods))
    cidx = [p2r["mean_harrell_c_index"][k] for k in mkeys]
    viol = [p2r["mean_censored_violation_rate"][k] * 100.0 for k in mkeys]
    tcidx = [p2r["temporal_mean_harrell_c_index"][k] for k in mkeys]

    ax.hlines(y, 0.60, cidx, color=[SLATE_LIGHT, SLATE, TEAL], linewidth=1.6)
    ax.scatter(cidx, y, color=[SLATE_LIGHT, SLATE, TEAL], s=52, zorder=3, label="Scaffold CV (n=34)")
    ax.scatter(tcidx, y, color="#FFFFFF", edgecolor=[SLATE_LIGHT, SLATE, TEAL], linewidths=1.4, marker="D", s=38, zorder=4, label="Temporal (n=27)")
    for yi, cv, vr in zip(y, cidx, viol):
        ax.text(cv + 0.008, yi, f"{cv:.3f}\n({vr:.0f}% viol.)", va="center", fontsize=7.0, color=CHARCOAL)
    ax.set_yticks(y)
    ax.set_yticklabels(methods, fontsize=7.8)
    ax.set_xlim(0.62, 0.855)
    ax.set_xlabel("Mean Harrell C-index")
    ax.set_title("A. Censored pIC50 Ranking", fontsize=9.0, fontweight="bold", loc="left", pad=8)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.legend(fontsize=6.9, loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=2)

    # Panel B: 22-regimen clinical combination tiers (individual dots + mean tick)
    ax = axes[1]
    tier_order = [
        ("safe_standard_of_care", "Safe\n(n=8)"),
        ("moderate_targeted_caution", "Moderate\n(n=5)"),
        ("high_risk_contraindicated", "High-Risk\n(n=9)"),
    ]
    rng = np.random.default_rng(42)
    tier_colors = [TEAL, SLATE, CHARCOAL]
    for xi, (tkey, tlbl) in enumerate(tier_order):
        vals = [r["dosed_max_score"] for r in combos["regimens"] if r["clinical_tier"] == tkey]
        jitter = rng.uniform(-0.14, 0.14, size=len(vals))
        ax.scatter(np.full(len(vals), xi) + jitter, vals, color=tier_colors[xi], s=26, alpha=0.82, zorder=3)
        mean_v = float(np.mean(vals))
        ax.hlines(mean_v, xi - 0.28, xi + 0.28, color=tier_colors[xi], linewidth=2.0, zorder=4)
        ax.text(xi, 0.97, f"μ = {mean_v:.2f}", ha="center", va="center", fontsize=6.9, fontweight="bold", color=tier_colors[xi])
    ax.axhline(0.75, color=RUST, linestyle="--", linewidth=0.85, zorder=1)
    ax.text(-0.42, 0.77, "CRITICAL (0.75)", ha="left", va="bottom", fontsize=6.4, color=RUST)
    ax.set_xticks(range(3))
    ax.set_xticklabels([t[1] for t in tier_order], fontsize=7.8)
    ax.set_xlim(-0.48, 2.48)
    ax.set_ylim(0.0, 1.06)
    ax.set_ylabel("Dosed Max Organ Score")
    ax.set_title("B. 22 Clinical Regimens (AUC = 0.958)", fontsize=9.0, fontweight="bold", loc="left", pad=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.text(
        1.0,
        -0.28,
        "v1.0.2: 0.785  →  v2.0.0: 0.931  →  v2.2.0: 0.958 (Top-1: 90.9%)",
        ha="center",
        va="top",
        transform=ax.get_xaxis_transform(),
        fontsize=6.5,
        color=SLATE,
    )

    # Panel C: Heuristic constant sensitivity sweeps (normalized [0,1] axis position)
    ax = axes[2]
    km_rows = sens["phase2_km"]["results"]
    tau_rows = sens["noise_floor_tau"]["results"]
    th_rows = sens["ddi_theta"]["results"]
    x_norm = np.linspace(0, 1, len(km_rows))
    ax.plot(x_norm, [r["roc_auc"] for r in km_rows], marker="o", ms=3.8, color=TEAL, linewidth=1.5, label="Km (250–4000 mg)")
    ax.plot(np.linspace(0, 1, len(tau_rows)), [r["roc_auc"] for r in tau_rows], marker="s", ms=3.4, color=CHARCOAL, linewidth=1.3, linestyle="--", label="τ (0.00–0.20)")
    ax.plot(np.linspace(0, 1, len(th_rows)), [r["roc_auc"] for r in th_rows], marker="^", ms=3.6, color=SLATE_LIGHT, linewidth=1.3, linestyle=":", label="θ floor (0.00–0.20)")
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_xticklabels(["Min", "Mid", "Max"], fontsize=7.8)
    ax.set_xlabel("Parameter Sweep Position")
    ax.set_ylim(0.90, 1.005)
    ax.set_ylabel("22-Regimen ROC-AUC")
    ax.set_title("C. Constant Sensitivity (0/8 Safe Crit.)", fontsize=9.0, fontweight="bold", loc="left", pad=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.legend(fontsize=6.8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)

    fig.tight_layout(w_pad=2.1)
    fig.savefig(OUT_DIR / "fig2_validation_and_calibration.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig2_validation_and_calibration.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3_double_blind() -> None:
    b4 = _load("benchmarks/results/blind_head_to_head_report.json")
    targets = list(b4["targets"].keys())
    labels = targets + ["Macro Mean"]
    y_pos = np.arange(len(labels))[::-1]

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.85), gridspec_kw={"width_ratios": [1.18, 1.02, 1.08]})

    # Panel A: Dot-whisker ROC-AUC (95% bootstrap CI)
    ax = axes[0]
    offset = 0.14
    for yi, lbl in zip(y_pos, labels):
        if lbl == "Macro Mean":
            adm = b4["macro_summary"]["admetify_mean_roc_auc"]
            ai = b4["macro_summary"]["admet_ai_mean_roc_auc"]
            ax.axhline(yi + 0.5, color=GRID, linewidth=0.9, linestyle="-")
            ax.scatter([adm], [yi + offset], color=TEAL, s=46, zorder=4)
            ax.scatter([ai], [yi - offset], color=SLATE, marker="s", s=38, zorder=4)
        else:
            d = b4["targets"][lbl]
            adm_v = d["admetify"]["roc_auc"]
            adm_ci = d["admetify"]["roc_auc_ci95"]
            ai_v = d["admet_ai"]["roc_auc"]
            ai_ci = d["admet_ai"]["roc_auc_ci95"]
            ax.plot(adm_ci, [yi + offset, yi + offset], color=TEAL, linewidth=1.35)
            ax.scatter([adm_v], [yi + offset], color=TEAL, s=36, zorder=4, label="ADMETify v2.2.0" if lbl == targets[0] else None)
            ax.plot(ai_ci, [yi - offset, yi - offset], color=SLATE, linewidth=1.35)
            ax.scatter([ai_v], [yi - offset], color=SLATE, marker="s", s=30, zorder=4, label="ADMET-AI (GNN)" if lbl == targets[0] else None)
    ax.axvline(0.50, color=SLATE_LIGHT, linestyle=":", linewidth=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.0)
    ax.set_xlim(0.56, 0.90)
    ax.set_xlabel("ROC-AUC (95% bootstrap CI)")
    ax.set_title("A. Double-Blind Ranking (n = 2,400)", fontsize=9.0, fontweight="bold", loc="left", pad=8)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.legend(fontsize=7.1, loc="upper center", bbox_to_anchor=(0.48, -0.20), ncol=2)

    # Panel B: Calibration dumbbell plot (ECE — lower is better)
    ax = axes[1]
    for yi, lbl in zip(y_pos, labels):
        if lbl == "Macro Mean":
            e_adm = b4["macro_summary"]["admetify_mean_ece"]
            e_ai = b4["macro_summary"]["admet_ai_mean_ece"]
            ax.axhline(yi + 0.5, color=GRID, linewidth=0.9)
        else:
            e_adm = b4["targets"][lbl]["admetify"]["ece"]
            e_ai = b4["targets"][lbl]["admet_ai"]["ece"]
        conn_col = TEAL if e_adm < e_ai else RUST
        ax.plot([e_adm, e_ai], [yi, yi], color=conn_col, linewidth=1.6, zorder=2)
        ax.scatter([e_adm], [yi], color=TEAL, s=38, zorder=4, label="ADMETify ECE" if lbl == targets[0] else None)
        ax.scatter([e_ai], [yi], color=SLATE, marker="s", s=32, zorder=4, label="ADMET-AI ECE" if lbl == targets[0] else None)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([""] * len(labels))
    ax.set_xlim(0.0, 0.34)
    ax.set_xlabel("Expected Calibration Error (↓ better)")
    ax.set_title("B. Calibration Error (5/6 wins)", fontsize=9.0, fontweight="bold", loc="left", pad=8)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.legend(fontsize=7.1, loc="upper center", bbox_to_anchor=(0.50, -0.20), ncol=2)

    # Panel C: Matched high-confidence AD subset (s_max >= 0.45)
    ax = axes[2]
    yc = np.arange(len(targets))[::-1]
    for yi, t in zip(yc, targets):
        hc = b4["targets"][t]["ad_stratified"]["high_confidence"]
        adm_h = hc["roc_auc"]
        ai_h = hc["admet_ai_roc_auc"]
        col = TEAL if adm_h >= ai_h else RUST
        ax.plot([ai_h, adm_h], [yi, yi], color=col, linewidth=1.5, zorder=2)
        ax.scatter([adm_h], [yi], color=TEAL, s=38, zorder=4, label="ADMETify" if t == targets[0] else None)
        ax.scatter([ai_h], [yi], color=SLATE, marker="s", s=32, zorder=4, label="ADMET-AI" if t == targets[0] else None)
        ax.text(max(adm_h, ai_h) + 0.015, yi, f"n={hc['n']}", va="center", fontsize=6.7, color=SLATE)
    ax.axvline(0.50, color=SLATE_LIGHT, linestyle=":", linewidth=0.8)
    ax.set_yticks(yc)
    ax.set_yticklabels(targets, fontsize=8.0)
    ax.set_xlim(0.38, 1.07)
    ax.set_xlabel("Matched ROC-AUC (s_max ≥ 0.45)")
    ax.set_title("C. High-Confidence AD Subset", fontsize=9.0, fontweight="bold", loc="left", pad=8)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.legend(fontsize=7.1, loc="upper center", bbox_to_anchor=(0.48, -0.20), ncol=2)

    fig.tight_layout(w_pad=1.7)
    fig.savefig(OUT_DIR / "fig3_double_blind_head_to_head.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig3_double_blind_head_to_head.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig4_ad_and_layer_c() -> None:
    ad = _load("benchmarks/results/ad_degradation_analysis.json")
    lc = _load("models/layer_c_metrics.json")

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.55), gridspec_kw={"width_ratios": [1.15, 1.05]})

    # Panel A: Selective prediction ROC-AUC vs min Tanimoto (hERG & P-gp)
    ax = axes[0]
    for tgt, col, ls, mk in (("hERG", TEAL, "-", "o"), ("P-gp", CHARCOAL, "--", "s")):
        pts = ad["targets"][tgt]["selective_curve"]
        xs = [p["min_tanimoto"] for p in pts]
        ys = [p["roc_auc"] for p in pts]
        lo = [p["roc_auc_ci95"][0] for p in pts]
        hi = [p["roc_auc_ci95"][1] for p in pts]
        ax.plot(xs, ys, color=col, linestyle=ls, marker=mk, ms=4.0, linewidth=1.6, label=f"{tgt} (n={ad['targets'][tgt]['n_novel']:,})")
        ax.fill_between(xs, lo, hi, color=col, alpha=0.08, linewidth=0)
    ax.axvline(0.45, color=SLATE_LIGHT, linestyle=":", linewidth=1.0)
    ax.text(0.44, 0.985, "High-conf. AD\n(s_max ≥ 0.45)", fontsize=6.7, color=SLATE, va="top", ha="right")
    ax.set_xlabel("Minimum Nearest-Neighbor Tanimoto (s_max)")
    ax.set_ylabel("ROC-AUC (95% bootstrap CI)")
    ax.set_ylim(0.70, 1.00)
    ax.set_title("A. Selective Prediction on Novel TDC Cohorts", fontsize=9.0, fontweight="bold", loc="left", pad=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.legend(fontsize=7.3, loc="upper center", bbox_to_anchor=(0.50, -0.22), ncol=2)

    # Panel B: Layer C quantitative ADME (nested 5x3 scaffold CV R2 & Spearman rho)
    ax = axes[1]
    order = [
        ("solubility_aqsoldb", "AqSolDB\n(mlp_reg, n=9,146)"),
        ("caco2_wang", "Caco-2\n(ridge, n=874)"),
        ("ppbr_az", "PPBR_AZ\n(ridge, n=1,774)"),
        ("clearance_hepatocyte_az", "Clearance_AZ\n(ridge, n=1,009)"),
    ]
    y = np.arange(len(order))[::-1]
    for yi, (key, lbl) in zip(y, order):
        nm = lc["endpoints"][key]["nested_cv_metrics"]
        ax.plot(nm["r2_ci95"], [yi + 0.13, yi + 0.13], color=TEAL, linewidth=1.5)
        ax.scatter([nm["r2"]], [yi + 0.13], color=TEAL, s=42, zorder=4, label="R² [95% CI]" if yi == y[0] else None)
        ax.plot(nm["spearman_ci95"], [yi - 0.13, yi - 0.13], color=CHARCOAL, linewidth=1.5)
        ax.scatter([nm["spearman"]], [yi - 0.13], color=CHARCOAL, marker="D", s=34, zorder=4, label="Spearman ρ [95% CI]" if yi == y[0] else None)
        ax.text(nm["r2_ci95"][1] + 0.02, yi + 0.13, f"{nm['r2']:.3f}", va="center", fontsize=6.9, color=TEAL)
        ax.text(nm["spearman_ci95"][1] + 0.02, yi - 0.13, f"{nm['spearman']:.3f}", va="center", fontsize=6.9, color=CHARCOAL)
    ax.set_yticks(y)
    ax.set_yticklabels([o[1] for o in order], fontsize=7.6)
    ax.set_xlim(0.0, 1.03)
    ax.set_xlabel("Nested 5×3 Scaffold CV Score")
    ax.set_title("B. Layer C Quantitative ADME (TDC)", fontsize=9.0, fontweight="bold", loc="left", pad=8)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.legend(fontsize=7.2, loc="upper center", bbox_to_anchor=(0.50, -0.22), ncol=2)

    fig.tight_layout(w_pad=2.3)
    fig.savefig(OUT_DIR / "fig4_ad_and_layer_c.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig4_ad_and_layer_c.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _apply_style()
    make_fig1_architecture()
    make_fig2_validation_and_calibration()
    make_fig3_double_blind()
    make_fig4_ad_and_layer_c()
    print(f"Generated 4 minimalist PDF+PNG figures -> {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
