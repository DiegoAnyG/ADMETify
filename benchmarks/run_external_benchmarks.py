"""Large-scale external clinical validation runner with ROC/PR curve export for ADMETify."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import urllib.request
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    brier_score_loss,
    matthews_corrcoef,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
    roc_curve,
)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.admet_bridge import AdmetBridge  # noqa: E402
from core.chemistry import InvalidSmilesError, StandardizedCompound, standardize_smiles  # noqa: E402
from core.metabolism import simulate_phase1_metabolites  # noqa: E402
from core.mixture_engine import MixtureEngine  # noqa: E402
from core.qsar import (  # noqa: E402
    QsarModelRegistry,
    bootstrap_binary_metrics_ci,
    compute_calibration_curve,
    expected_calibration_error,
    select_optimal_threshold,
)

DEFAULT_CACHE_DIR = Path("/tmp/admetify_external_benchmarks")
DEFAULT_PROBE_DIR = Path("/tmp/admetify_ext_probe")
DEFAULT_FDA_DDI_PATH = ROOT / "benchmarks" / "external_fda_ddi.json"
DEFAULT_RESULTS_DIR = ROOT / "benchmarks" / "results"

# Pre-specified a priori decision thresholds (never tuned on external test sets).
PRE_SPECIFIED_B3DB_THRESHOLD = 0.50
PRE_SPECIFIED_DILI_ORGAN_THRESHOLD = 0.25  # Matches ALERT_THRESHOLDS "moderate" cutoff
PRE_SPECIFIED_HEP_PROXY_THRESHOLD = 0.50
PRE_SPECIFIED_FDA_DDI_THRESHOLD = 0.01

EXTERNAL_DATASET_URLS: dict[str, str] = {
    "b3db.tsv": "https://raw.githubusercontent.com/theochem/B3DB/main/B3DB/B3DB_classification.tsv",
    "tdc_dili.tab": "https://dataverse.harvard.edu/api/access/datafile/4259585",
    "tdc_herg.tab": "https://dataverse.harvard.edu/api/access/datafile/4259588",
    "tdc_pgp.tab": "https://dataverse.harvard.edu/api/access/datafile/4259597",
}


def ensure_external_datasets(cache_dir: Path = DEFAULT_CACHE_DIR) -> dict[str, Path]:
    """Ensure B3DB and TDC benchmark files exist locally, downloading if absent."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for fname, url in EXTERNAL_DATASET_URLS.items():
        dest = cache_dir / fname
        if not dest.exists():
            probe_file = DEFAULT_PROBE_DIR / fname
            if probe_file.exists():
                shutil.copy2(probe_file, dest)
            else:
                req = urllib.request.Request(url, headers={"User-Agent": "ADMETify-ExternalBenchmark/1.0"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    dest.write_bytes(resp.read())
        paths[fname] = dest
    return paths


def _downsample_xy(x_arr: np.ndarray, y_arr: np.ndarray, max_points: int = 250) -> tuple[list[float], list[float]]:
    if len(x_arr) <= max_points:
        return [round(float(v), 4) for v in x_arr], [round(float(v), 4) for v in y_arr]
    idxs = np.linspace(0, len(x_arr) - 1, max_points, dtype=int)
    return [round(float(x_arr[i]), 4) for i in idxs], [round(float(y_arr[i]), 4) for i in idxs]


def _compute_binary_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    decision_threshold: float | None = None,
    threshold_policy: str = "pre_specified_a_priori",
    n_bootstrap: int = 1000,
    include_calibration: bool = False,
) -> dict[str, Any]:
    roc_auc = float(roc_auc_score(y_true, scores))
    pr_auc = float(average_precision_score(y_true, scores))

    if decision_threshold is None:
        thr = select_optimal_threshold(y_true, scores)
        effective_policy = "exploratory_in_sample"
    else:
        thr = float(decision_threshold)
        effective_policy = threshold_policy

    preds = (scores >= thr).astype(int)
    mcc = float(matthews_corrcoef(y_true, preds)) if len(np.unique(preds)) > 1 else 0.0
    sens = float(recall_score(y_true, preds, pos_label=1, zero_division=0))
    spec = float(recall_score(y_true, preds, pos_label=0, zero_division=0))

    cis = bootstrap_binary_metrics_ci(
        y_true,
        scores,
        threshold=thr,
        preds=preds,
        n_bootstrap=n_bootstrap,
        seed=42,
        include_calibration=include_calibration,
    )

    fpr, tpr, _ = roc_curve(y_true, scores)
    prec, rec, _ = precision_recall_curve(y_true, scores)
    fpr_s, tpr_s = _downsample_xy(fpr, tpr)
    rec_s, prec_s = _downsample_xy(rec[::-1], prec[::-1])

    payload: dict[str, Any] = {
        "n": int(len(y_true)),
        "n_pos": int(np.sum(y_true == 1)),
        "n_neg": int(np.sum(y_true == 0)),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "threshold": round(thr, 4),
        "threshold_policy": effective_policy,
        "mcc": round(mcc, 4),
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        **cis,
        "n_bootstrap": int(n_bootstrap),
        "roc_curve": {"fpr": fpr_s, "tpr": tpr_s},
        "pr_curve": {"recall": rec_s, "precision": prec_s},
    }
    if include_calibration:
        payload["brier_score"] = round(float(brier_score_loss(y_true, scores)), 4)
        payload["ece"] = expected_calibration_error(y_true, scores)
        payload["calibration_bins"] = compute_calibration_curve(y_true, scores, n_bins=10)
    return payload


def evaluate_b3db(path: Path, bridge: AdmetBridge | None = None) -> dict[str, Any]:
    """Evaluate BBB permeability gating against B3DB (Meng et al., Sci. Data 2021)."""
    df = pd.read_csv(path, sep="\t")
    active_bridge = bridge or AdmetBridge(prefer_ml=False)
    valid_cmpds: list[StandardizedCompound] = []
    ys: list[int] = []
    skipped = 0

    for smi, lbl in zip(df["SMILES"], df["BBB+/BBB-"]):
        if not isinstance(smi, str) or lbl not in ("BBB+", "BBB-"):
            skipped += 1
            continue
        try:
            std = standardize_smiles(smi)
        except InvalidSmilesError:
            skipped += 1
            continue
        if not std.applicability_domain["in_domain"]:
            skipped += 1
            continue
        ys.append(1 if lbl == "BBB+" else 0)
        valid_cmpds.append(std)

    preds = active_bridge.predict_batch(valid_cmpds)
    scores = [float(p.access_factors["bbb_permeability"]) for p in preds]

    metrics = _compute_binary_metrics(
        np.array(ys),
        np.array(scores),
        decision_threshold=PRE_SPECIFIED_B3DB_THRESHOLD,
        threshold_policy="pre_specified_a_priori",
    )
    metrics["skipped_invalid_or_ood"] = skipped
    metrics["admet_backend"] = active_bridge.backend_name
    metrics["source"] = "B3DB (Meng et al., Sci. Data 2021)"
    return metrics


def _collect_tdc_target_records(
    path: Path,
    target_symbol: str,
    registry: QsarModelRegistry,
) -> tuple[list[tuple[int, float, float, bool, float, bool]], int]:
    df = pd.read_csv(path, sep="\t")
    records: list[tuple[int, float, float, bool, float, bool]] = []
    skipped = 0

    for smi, lbl in zip(df["Drug"], df["Y"]):
        try:
            std = standardize_smiles(str(smi))
        except InvalidSmilesError:
            skipped += 1
            continue
        if not std.applicability_domain["in_domain"]:
            skipped += 1
            continue
        pred = registry.predict_inhibitor_prob(target_symbol, std)
        if pred is None:
            continue
        records.append(
            (
                int(lbl),
                float(pred["probability"]),
                float(pred["threshold"]),
                bool(pred["in_model_domain"]),
                float(pred["max_train_tanimoto"]),
                bool(pred.get("in_descriptor_box", True)),
            )
        )
    return records, skipped


def evaluate_tdc_target(
    path: Path,
    target_symbol: str,
    registry: QsarModelRegistry,
) -> dict[str, Any]:
    """Evaluate a calibrated QSAR target classifier against an external TDC cohort."""
    records, skipped = _collect_tdc_target_records(path, target_symbol, registry)

    cohorts: dict[str, Any] = {}
    for cohort_name, predicate in (
        ("all_in_domain", lambda r: True),
        ("novel_only", lambda r: r[4] < 0.999),
        ("novel_in_ad", lambda r: r[4] < 0.999 and r[3]),
    ):
        sub = [r for r in records if predicate(r)]
        ys = np.array([r[0] for r in sub], dtype=np.int32)
        ps = np.array([r[1] for r in sub], dtype=np.float64)
        thr = float(sub[0][2]) if sub else 0.50
        cohorts[cohort_name] = _compute_binary_metrics(
            ys,
            ps,
            decision_threshold=thr,
            threshold_policy="from_training_scaffold_cv",
            include_calibration=True,
        )

    return {
        "target": target_symbol,
        "skipped_invalid_or_ood": skipped,
        "cohorts": cohorts,
    }


def evaluate_tdc_dili(path: Path, bridge: AdmetBridge | None = None) -> dict[str, Any]:
    """Evaluate holistic organ-liver score vs. hepatotoxicity proxy on TDC DILI."""
    df = pd.read_csv(path, sep="\t")
    active_bridge = bridge or AdmetBridge(prefer_ml=False)
    engine = MixtureEngine(admet_bridge=active_bridge)
    valid_cmpds: list[StandardizedCompound] = []
    ys: list[int] = []
    skipped = 0

    for smi, lbl in zip(df["Drug"], df["Y"]):
        try:
            std = standardize_smiles(str(smi))
        except InvalidSmilesError:
            skipped += 1
            continue
        if not std.applicability_domain["in_domain"]:
            skipped += 1
            continue
        valid_cmpds.append(std)
        ys.append(int(lbl))

    # Warm batch cache for parents + generated Phase I metabolites in one pass.
    all_met_cmpds = [
        met.compound
        for std in valid_cmpds
        for met in simulate_phase1_metabolites(std, max_generations=1, max_metabolites=6)
    ]
    active_bridge.predict_batch([*valid_cmpds, *all_met_cmpds])

    liver_on: list[float] = []
    liver_no_met: list[float] = []
    hep_proxy: list[float] = []
    for idx, std in enumerate(valid_cmpds):
        res_on = engine.evaluate([(f"DILI_{idx}", std.canonical_smiles)], simulate_metabolites=True)
        res_off = engine.evaluate([(f"DILI_{idx}", std.canonical_smiles)], simulate_metabolites=False)
        liver_on.append(float(res_on["organs"]["organ-liver"]["score"]))
        liver_no_met.append(float(res_off["organs"]["organ-liver"]["score"]))
        hep_proxy.append(float(res_on["compounds"][0]["admet"]["hepatotoxicity_risk"]))

    y_arr = np.array(ys, dtype=np.int32)
    full_metrics = _compute_binary_metrics(
        y_arr,
        np.array(liver_on),
        decision_threshold=PRE_SPECIFIED_DILI_ORGAN_THRESHOLD,
        threshold_policy="pre_specified_a_priori",
    )
    no_met_metrics = _compute_binary_metrics(
        y_arr,
        np.array(liver_no_met),
        decision_threshold=PRE_SPECIFIED_DILI_ORGAN_THRESHOLD,
        threshold_policy="pre_specified_a_priori",
    )
    proxy_metrics = _compute_binary_metrics(
        y_arr,
        np.array(hep_proxy),
        decision_threshold=PRE_SPECIFIED_HEP_PROXY_THRESHOLD,
        threshold_policy="pre_specified_a_priori",
    )
    proxy_key = "admet_ai_dili_model" if active_bridge.backend_name == "admet_ai" else "pfizer_3_75_heuristic"
    return {
        "admet_backend": active_bridge.backend_name,
        "skipped_invalid_or_ood": skipped,
        "organ_liver_full": full_metrics,
        "organ_liver_no_metabolism": {
            "roc_auc": no_met_metrics["roc_auc"],
            "pr_auc": no_met_metrics["pr_auc"],
        },
        proxy_key: {
            "roc_auc": proxy_metrics["roc_auc"],
            "pr_auc": proxy_metrics["pr_auc"],
            "mcc": proxy_metrics["mcc"],
            "sensitivity": proxy_metrics["sensitivity"],
            "specificity": proxy_metrics["specificity"],
        },
    }


def evaluate_fda_ddi_cohort(path: Path = DEFAULT_FDA_DDI_PATH) -> dict[str, Any]:
    """Evaluate 60-pair FDA Clinical DDI and orthogonal non-interacting cohort."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    engine = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False))

    ys: list[int] = []
    scores: list[float] = []
    pair_details: list[dict[str, Any]] = []

    for pair in payload["pairs"]:
        a = pair["drug_a"]
        b = pair["drug_b"]
        res = engine.evaluate([(a["name"], a["smiles"]), (b["name"], b["smiles"])])
        max_score = max(
            (float(m.get("severity_index", 0.5 * m.get("mean_affinity", 0.0))) for m in res["mixture_interactions"]),
            default=0.0,
        )
        ys.append(int(pair["label"]))
        scores.append(max_score)
        pair_details.append(
            {
                "pair_id": pair["pair_id"],
                "label": int(pair["label"]),
                "primary_target": pair["primary_target"],
                "max_interaction_score": round(max_score, 4),
                "interaction_types": sorted({m["type"] for m in res["mixture_interactions"]}),
            }
        )

    y_arr = np.array(ys, dtype=np.int32)
    s_arr = np.array(scores, dtype=np.float64)
    metrics = _compute_binary_metrics(
        y_arr,
        s_arr,
        decision_threshold=PRE_SPECIFIED_FDA_DDI_THRESHOLD,
        threshold_policy="pre_specified_a_priori",
    )
    metrics["details"] = pair_details
    return metrics


def export_roc_pr_figure(
    summary: dict[str, Any],
    out_svg: Path,
    out_png: Path,
) -> None:
    """Export publication-quality ROC and Precision-Recall curves as SVG and PNG."""
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    ddi_m = summary["fda_ddi"]
    pgp_m = summary["tdc_pgp"]["cohorts"]["novel_only"]
    herg_m = summary["tdc_herg"]["cohorts"]["novel_only"]
    b3db_m = summary["b3db"]
    dili_m = summary["tdc_dili"]["organ_liver_full"]
    series = [
        (f"FDA Clinical DDI (n={ddi_m['n']:,})", ddi_m, "#0072B2"),
        (f"TDC P-gp Novel (n={pgp_m['n']:,})", pgp_m, "#009E73"),
        (f"TDC hERG Novel (n={herg_m['n']:,})", herg_m, "#D55E00"),
        (f"B3DB BBB (n={b3db_m['n']:,})", b3db_m, "#CC79A7"),
        (f"TDC DILI Liver (n={dili_m['n']:,})", dili_m, "#E69F00"),
    ]

    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(12.2, 5.2), dpi=180)
    for label, m, color in series:
        ci = m["roc_auc_ci95"]
        roc_lbl = f"{label}: AUC={m['roc_auc']:.3f} [{ci[0]:.3f}-{ci[1]:.3f}]"
        ax_roc.plot(m["roc_curve"]["fpr"], m["roc_curve"]["tpr"], label=roc_lbl, color=color, lw=2.0)

        pr_lbl = f"{label}: PR-AUC={m['pr_auc']:.3f}"
        ax_pr.plot(m["pr_curve"]["recall"], m["pr_curve"]["precision"], label=pr_lbl, color=color, lw=2.0)

    ax_roc.plot([0, 1], [0, 1], "--", color="#64748b", lw=1.2, label="Random baseline (0.500)")
    ax_roc.set_title("External Clinical ROC Curves", fontsize=12, fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate (1 - Specificity)")
    ax_roc.set_ylabel("True Positive Rate (Sensitivity)")
    ax_roc.set_xlim(0.0, 1.0)
    ax_roc.set_ylim(0.0, 1.02)
    ax_roc.grid(alpha=0.25)
    ax_roc.legend(loc="lower right", fontsize=8.0, frameon=True)

    ax_pr.set_title("External Clinical Precision-Recall Curves", fontsize=12, fontweight="bold")
    ax_pr.set_xlabel("Recall (Sensitivity)")
    ax_pr.set_ylabel("Precision (PPV)")
    ax_pr.set_xlim(0.0, 1.0)
    ax_pr.set_ylim(0.0, 1.04)
    ax_pr.grid(alpha=0.25)
    ax_pr.legend(loc="lower left", fontsize=8.0, frameon=True)

    fig.suptitle("ADMETify — Large-Scale External Clinical Validation", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_svg, format="svg", bbox_inches="tight")
    fig.savefig(out_png, format="png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_external_benchmarks(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> dict[str, Any]:
    """Run all external benchmarks and write JSON summary plus ROC/PR figures."""
    paths = ensure_external_datasets(cache_dir=cache_dir)
    registry = QsarModelRegistry.load()
    assert registry is not None, "Trained QSAR registry must exist."

    b3db = evaluate_b3db(paths["b3db.tsv"])
    tdc_herg = evaluate_tdc_target(paths["tdc_herg.tab"], "hERG", registry)
    tdc_pgp = evaluate_tdc_target(paths["tdc_pgp.tab"], "P-gp", registry)
    tdc_dili = evaluate_tdc_dili(paths["tdc_dili.tab"])
    fda_ddi = evaluate_fda_ddi_cohort(DEFAULT_FDA_DDI_PATH)

    summary = {
        "b3db": b3db,
        "tdc_herg": tdc_herg,
        "tdc_pgp": tdc_pgp,
        "tdc_dili": tdc_dili,
        "fda_ddi": fda_ddi,
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    summary_path = results_dir / "external_benchmark_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    export_roc_pr_figure(
        summary,
        out_svg=results_dir / "external_roc_pr_curves.svg",
        out_png=results_dir / "external_roc_pr_curves.png",
    )
    return summary


def run_admet_ai_ablation(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    admet_python: str | None = None,
) -> dict[str, Any]:
    """Compare batched admet-ai ML backend vs RDKit heuristic fallback on B3DB and TDC DILI."""
    paths = ensure_external_datasets(cache_dir=cache_dir)
    fb_bridge = AdmetBridge(prefer_ml=False)
    ml_bridge = AdmetBridge(prefer_ml=True, python_executable=admet_python)
    if ml_bridge.backend_name != "admet_ai":
        raise RuntimeError(
            "admet-ai backend is not active; pass --admet-python or set ADMETIFY_ADMET_PYTHON."
        )

    b3db_fb = evaluate_b3db(paths["b3db.tsv"], bridge=fb_bridge)
    b3db_ml = evaluate_b3db(paths["b3db.tsv"], bridge=ml_bridge)
    dili_fb = evaluate_tdc_dili(paths["tdc_dili.tab"], bridge=fb_bridge)
    dili_ml = evaluate_tdc_dili(paths["tdc_dili.tab"], bridge=ml_bridge)

    ablation = {
        "provenance_note": (
            "admet-ai Chemprop ensembles were trained on TDC cohorts including BBB_Martins and DILI; "
            "therefore admet-ai numbers on B3DB and TDC DILI represent an in-distribution ML reference "
            "rather than zero-leakage external validation (whereas RDKit fallback and scaffold-CV ChEMBL "
            "QSAR models remain strictly zero-leakage)."
        ),
        "b3db": {
            "rdkit_fallback": {
                "n": b3db_fb["n"],
                "roc_auc": b3db_fb["roc_auc"],
                "roc_auc_ci95": b3db_fb["roc_auc_ci95"],
                "pr_auc": b3db_fb["pr_auc"],
                "mcc": b3db_fb["mcc"],
                "sensitivity": b3db_fb["sensitivity"],
                "specificity": b3db_fb["specificity"],
            },
            "admet_ai": {
                "n": b3db_ml["n"],
                "roc_auc": b3db_ml["roc_auc"],
                "roc_auc_ci95": b3db_ml["roc_auc_ci95"],
                "pr_auc": b3db_ml["pr_auc"],
                "mcc": b3db_ml["mcc"],
                "sensitivity": b3db_ml["sensitivity"],
                "specificity": b3db_ml["specificity"],
            },
            "roc_auc_delta": round(b3db_ml["roc_auc"] - b3db_fb["roc_auc"], 4),
        },
        "tdc_dili": {
            "rdkit_fallback_organ_liver": {
                "n": dili_fb["organ_liver_full"]["n"],
                "roc_auc": dili_fb["organ_liver_full"]["roc_auc"],
                "roc_auc_ci95": dili_fb["organ_liver_full"]["roc_auc_ci95"],
                "pr_auc": dili_fb["organ_liver_full"]["pr_auc"],
                "pfizer_3_75": dili_fb["pfizer_3_75_heuristic"],
            },
            "admet_ai_organ_liver": {
                "n": dili_ml["organ_liver_full"]["n"],
                "roc_auc": dili_ml["organ_liver_full"]["roc_auc"],
                "roc_auc_ci95": dili_ml["organ_liver_full"]["roc_auc_ci95"],
                "pr_auc": dili_ml["organ_liver_full"]["pr_auc"],
                "admet_ai_dili_head": dili_ml["admet_ai_dili_model"],
            },
            "organ_liver_roc_auc_delta": round(
                dili_ml["organ_liver_full"]["roc_auc"] - dili_fb["organ_liver_full"]["roc_auc"], 4
            ),
        },
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / "admet_ai_ablation.json"
    out_path.write_text(json.dumps(ablation, indent=2) + "\n", encoding="utf-8")
    return ablation


def _summarize_subset(
    sub: list[tuple[int, float, float, bool, float, bool]],
    n_bootstrap: int = 1000,
) -> dict[str, Any]:
    n = len(sub)
    if n == 0:
        return {"n": 0, "n_pos": 0, "n_neg": 0, "roc_auc": None, "pr_auc": None, "mcc": None}
    ys = np.array([r[0] for r in sub], dtype=np.int32)
    ps = np.array([r[1] for r in sub], dtype=np.float64)
    n_pos = int(np.sum(ys == 1))
    n_neg = int(np.sum(ys == 0))
    if n_pos == 0 or n_neg == 0:
        return {"n": n, "n_pos": n_pos, "n_neg": n_neg, "roc_auc": None, "pr_auc": None, "mcc": None}
    thr = float(sub[0][2])
    m = _compute_binary_metrics(
        ys,
        ps,
        decision_threshold=thr,
        threshold_policy="from_training_scaffold_cv",
        n_bootstrap=n_bootstrap,
    )
    return {
        "n": m["n"],
        "n_pos": m["n_pos"],
        "n_neg": m["n_neg"],
        "roc_auc": m["roc_auc"],
        "roc_auc_ci95": m["roc_auc_ci95"],
        "pr_auc": m["pr_auc"],
        "pr_auc_ci95": m["pr_auc_ci95"],
        "mcc": m["mcc"],
        "mcc_ci95": m["mcc_ci95"],
        "sensitivity": m["sensitivity"],
        "sensitivity_ci95": m["sensitivity_ci95"],
        "specificity": m["specificity"],
        "specificity_ci95": m["specificity_ci95"],
    }


def export_ad_degradation_figure(
    analysis: dict[str, Any],
    out_svg: Path,
    out_png: Path,
) -> None:
    """Export 2-panel AD chemical-novelty degradation and selective-prediction curves."""
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax_bins, ax_sel) = plt.subplots(1, 2, figsize=(12.2, 5.0), dpi=180)
    colors = {"hERG": "#D55E00", "P-gp": "#009E73"}
    text_colors = {"hERG": "#A84300", "P-gp": "#006B4F"}
    label_bbox = dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88)

    # Panel A: ROC-AUC across nearest-neighbor Tanimoto bins
    bins = analysis["similarity_bins"]
    x_pos = np.arange(len(bins))
    target_items = list(analysis["targets"].items())
    series_aucs: dict[str, list[float]] = {}
    series_ns: dict[str, list[int]] = {}
    for target_sym, target_data in target_items:
        aucs = [
            target_data["bins"][b]["roc_auc"] if target_data["bins"][b]["roc_auc"] is not None else np.nan
            for b in bins
        ]
        ns = [target_data["bins"][b]["n"] for b in bins]
        series_aucs[target_sym] = aucs
        series_ns[target_sym] = ns
        ax_bins.plot(
            x_pos,
            aucs,
            marker="o",
            lw=2.2,
            color=colors.get(target_sym, "#0072B2"),
            label=f"TDC {target_sym} Novel (n={target_data['n_novel']})",
            zorder=3,
        )

    for xi in range(len(bins)):
        vals = [
            (series_aucs[sym][xi], sym, series_ns[sym][xi])
            for sym, _ in target_items
            if np.isfinite(series_aucs[sym][xi])
        ]
        vals.sort(key=lambda item: item[0])
        for rank, (yi, sym, ni) in enumerate(vals):
            place_above = rank == len(vals) - 1
            ax_bins.annotate(
                f"{yi:.3f}\n(n={ni})",
                (xi, yi),
                textcoords="offset points",
                xytext=(0, 10 if place_above else -12),
                ha="center",
                va="bottom" if place_above else "top",
                fontsize=7.8,
                color=text_colors.get(sym, "#111827"),
                bbox=label_bbox,
                zorder=4,
            )

    ax_bins.set_xticks(x_pos)
    ax_bins.set_xticklabels(bins)
    ax_bins.set_ylim(0.50, 1.05)
    ax_bins.set_xlabel("Nearest-Neighbor ChEMBL Tanimoto Similarity Bin")
    ax_bins.set_ylabel("Out-of-Sample ROC-AUC")
    ax_bins.set_title("A. Performance Degradation Under Chemical Novelty", fontsize=11, fontweight="bold")
    ax_bins.spines["top"].set_visible(False)
    ax_bins.spines["right"].set_visible(False)
    ax_bins.grid(color="#E5E7EB", linewidth=0.7, alpha=0.8)
    ax_bins.legend(loc="lower right", fontsize=8.5, frameon=True)

    # Panel B: Selective prediction (Coverage vs ROC-AUC) across AD cutoffs
    for target_sym, target_data in target_items:
        pts = [p for p in target_data["selective_curve"] if p["roc_auc"] is not None]
        covs = [p["coverage"] * 100.0 for p in pts]
        aucs = [p["roc_auc"] for p in pts]
        ax_sel.plot(
            covs,
            aucs,
            marker="s",
            lw=2.2,
            color=colors.get(target_sym, "#0072B2"),
            label=f"{target_sym} ROC-AUC vs. AD Coverage",
            zorder=3,
        )
        for p in pts:
            if p["min_tanimoto"] in (0.0, 0.20, 0.45):
                lbl = "All" if p["min_tanimoto"] == 0.0 else f"AD>={p['min_tanimoto']:.2f}"
                if p["min_tanimoto"] == 0.0:
                    offset, ha, va = (4, -13), "left", "top"
                elif p["min_tanimoto"] == 0.20:
                    offset, ha, va = (0, -14), "center", "top"
                elif target_sym == "P-gp":
                    offset, ha, va = (-6, 10), "right", "bottom"
                else:
                    offset, ha, va = (0, 10), "center", "bottom"
                ax_sel.annotate(
                    lbl,
                    (p["coverage"] * 100.0, p["roc_auc"]),
                    textcoords="offset points",
                    xytext=offset,
                    ha=ha,
                    va=va,
                    fontsize=7.8,
                    color=text_colors.get(target_sym, "#111827"),
                    bbox=label_bbox,
                    zorder=4,
                )

    ax_sel.invert_xaxis()
    ax_sel.set_ylim(0.75, 1.00)
    ax_sel.set_xlabel("Cohort Coverage Kept Within Applicability Domain (%)")
    ax_sel.set_ylabel("Retained In-Domain ROC-AUC")
    ax_sel.set_title("B. Selective Prediction (Abstention) Trade-Off", fontsize=11, fontweight="bold")
    ax_sel.spines["top"].set_visible(False)
    ax_sel.spines["right"].set_visible(False)
    ax_sel.grid(color="#E5E7EB", linewidth=0.7, alpha=0.8)
    ax_sel.legend(loc="lower right", fontsize=8.5, frameon=True)

    fig.suptitle(
        "ADMETify: Applicability Domain Stratification and Selective Prediction",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_svg, format="svg", bbox_inches="tight")
    fig.savefig(out_png, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def evaluate_ad_degradation(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> dict[str, Any]:
    """Quantify QSAR ROC-AUC/MCC across Tanimoto bins and selective AD abstention thresholds."""
    paths = ensure_external_datasets(cache_dir=cache_dir)
    registry = QsarModelRegistry.load()
    assert registry is not None, "Trained QSAR registry must exist."

    bin_specs = (
        ("<0.30", 0.0, 0.30),
        ("0.30-0.50", 0.30, 0.50),
        ("0.50-0.70", 0.50, 0.70),
        (">=0.70", 0.70, 0.999),
    )
    cutoffs = (0.0, 0.20, 0.30, 0.40, 0.45, 0.50, 0.60, 0.70)
    target_files = (
        ("hERG", paths["tdc_herg.tab"]),
        ("P-gp", paths["tdc_pgp.tab"]),
    )

    targets_out: dict[str, Any] = {}
    for target_sym, fpath in target_files:
        records, skipped = _collect_tdc_target_records(fpath, target_sym, registry)
        novel_records = [r for r in records if r[4] < 0.999]
        n_novel = len(novel_records)

        bins_out: dict[str, Any] = {}
        for label, lo, hi in bin_specs:
            sub = [r for r in novel_records if lo <= r[4] < hi]
            bins_out[label] = _summarize_subset(sub)

        selective_out: list[dict[str, Any]] = []
        for cutoff in cutoffs:
            if cutoff <= 0.0:
                sub = novel_records
            else:
                sub = [r for r in novel_records if r[4] >= cutoff and r[5]]
            m = _summarize_subset(sub)
            m["min_tanimoto"] = cutoff
            m["coverage"] = round(len(sub) / n_novel, 4) if n_novel else 0.0
            selective_out.append(m)

        targets_out[target_sym] = {
            "n_all_in_domain": len(records),
            "n_novel": n_novel,
            "skipped_invalid_or_ood": skipped,
            "bins": bins_out,
            "selective_curve": selective_out,
        }

    analysis = {
        "similarity_bins": [b[0] for b in bin_specs],
        "selective_cutoffs": list(cutoffs),
        "tier_boundaries": {
            "out_of_domain_lt": 0.20,
            "borderline_extrapolation": [0.20, 0.45],
            "high_confidence_ge": 0.45,
        },
        "targets": targets_out,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "ad_degradation_analysis.json").write_text(
        json.dumps(analysis, indent=2) + "\n", encoding="utf-8"
    )
    export_ad_degradation_figure(
        analysis,
        out_svg=results_dir / "ad_degradation_curves.svg",
        out_png=results_dir / "ad_degradation_curves.png",
    )
    return analysis


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ADMETify large-scale external clinical benchmarks.")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--admet-python", type=str, default=None)
    parser.add_argument("--compare-admet-ai", action="store_true")
    parser.add_argument("--ad-degradation", action="store_true")
    args = parser.parse_args()

    if args.ad_degradation:
        analysis = evaluate_ad_degradation(cache_dir=args.cache_dir, results_dir=args.results_dir)
        print("=== ADMETify AD Chemical-Novelty Degradation Analysis ===")
        for sym, tdata in analysis["targets"].items():
            bin_str = " | ".join(
                f"{b}: AUC={tdata['bins'][b]['roc_auc']} (n={tdata['bins'][b]['n']})"
                for b in analysis["similarity_bins"]
            )
            print(f"{sym:5s} (novel n={tdata['n_novel']}): {bin_str}")
        return

    if args.compare_admet_ai:
        ablation = run_admet_ai_ablation(
            cache_dir=args.cache_dir,
            results_dir=args.results_dir,
            admet_python=args.admet_python,
        )
        print("=== ADMETify admet-ai vs RDKit Fallback External Ablation ===")
        b3 = ablation["b3db"]
        di = ablation["tdc_dili"]
        print(
            f"B3DB BBB (n={b3['admet_ai']['n']}): rdkit AUC={b3['rdkit_fallback']['roc_auc']:.4f} | "
            f"admet-ai AUC={b3['admet_ai']['roc_auc']:.4f} ({b3['roc_auc_delta']:+.4f})"
        )
        print(
            f"TDC DILI (n={di['admet_ai_organ_liver']['n']}): "
            f"rdkit organ-liver AUC={di['rdkit_fallback_organ_liver']['roc_auc']:.4f} "
            f"(Pfizer3/75={di['rdkit_fallback_organ_liver']['pfizer_3_75']['roc_auc']:.4f}) | "
            f"admet-ai organ-liver AUC={di['admet_ai_organ_liver']['roc_auc']:.4f} "
            f"(DILI head={di['admet_ai_organ_liver']['admet_ai_dili_head']['roc_auc']:.4f})"
        )
        return

    summary = run_external_benchmarks(cache_dir=args.cache_dir, results_dir=args.results_dir)
    print("=== ADMETify Large-Scale External Clinical Validation ===")
    ddi = summary["fda_ddi"]
    herg = summary["tdc_herg"]["cohorts"]["novel_only"]
    pgp = summary["tdc_pgp"]["cohorts"]["novel_only"]
    b3db = summary["b3db"]
    dili = summary["tdc_dili"]["organ_liver_full"]
    print(f"FDA Clinical DDI (n={ddi['n']})     : AUC={ddi['roc_auc']:.4f} {ddi['roc_auc_ci95']} | PR={ddi['pr_auc']:.4f} | Sens={ddi['sensitivity']:.1%} Spec={ddi['specificity']:.1%} MCC={ddi['mcc']:.3f}")
    print(f"TDC hERG Novel   (n={herg['n']})    : AUC={herg['roc_auc']:.4f} {herg['roc_auc_ci95']} | PR={herg['pr_auc']:.4f} | Sens={herg['sensitivity']:.1%} Spec={herg['specificity']:.1%} MCC={herg['mcc']:.3f}")
    print(f"TDC P-gp Novel   (n={pgp['n']})   : AUC={pgp['roc_auc']:.4f} {pgp['roc_auc_ci95']} | PR={pgp['pr_auc']:.4f} | Sens={pgp['sensitivity']:.1%} Spec={pgp['specificity']:.1%} MCC={pgp['mcc']:.3f}")
    print(f"B3DB BBB         (n={b3db['n']})   : AUC={b3db['roc_auc']:.4f} {b3db['roc_auc_ci95']} | PR={b3db['pr_auc']:.4f} | Sens={b3db['sensitivity']:.1%} Spec={b3db['specificity']:.1%} MCC={b3db['mcc']:.3f}")
    print(f"TDC DILI Liver   (n={dili['n']})    : AUC={dili['roc_auc']:.4f} {dili['roc_auc_ci95']} | PR={dili['pr_auc']:.4f} | (Pfizer 3/75 AUC={summary['tdc_dili']['pfizer_3_75_heuristic']['roc_auc']:.4f})")


if __name__ == "__main__":
    main()
