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
from core.chemistry import InvalidSmilesError, standardize_smiles  # noqa: E402
from core.mixture_engine import MixtureEngine  # noqa: E402
from core.qsar import (  # noqa: E402
    QsarModelRegistry,
    bootstrap_roc_auc_ci,
    expected_calibration_error,
    select_optimal_threshold,
)

DEFAULT_CACHE_DIR = Path("/tmp/admetify_external_benchmarks")
DEFAULT_PROBE_DIR = Path("/tmp/admetify_ext_probe")
DEFAULT_FDA_DDI_PATH = ROOT / "benchmarks" / "external_fda_ddi.json"
DEFAULT_RESULTS_DIR = ROOT / "benchmarks" / "results"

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
    n_bootstrap: int = 500,
    include_calibration: bool = False,
) -> dict[str, Any]:
    roc_auc = float(roc_auc_score(y_true, scores))
    roc_ci95 = bootstrap_roc_auc_ci(y_true, scores, n_bootstrap=n_bootstrap, seed=42)
    pr_auc = float(average_precision_score(y_true, scores))

    thr = select_optimal_threshold(y_true, scores) if decision_threshold is None else float(decision_threshold)
    preds = (scores >= thr).astype(int)
    mcc = float(matthews_corrcoef(y_true, preds)) if len(np.unique(preds)) > 1 else 0.0
    sens = float(recall_score(y_true, preds, pos_label=1, zero_division=0))
    spec = float(recall_score(y_true, preds, pos_label=0, zero_division=0))

    fpr, tpr, _ = roc_curve(y_true, scores)
    prec, rec, _ = precision_recall_curve(y_true, scores)
    fpr_s, tpr_s = _downsample_xy(fpr, tpr)
    rec_s, prec_s = _downsample_xy(rec[::-1], prec[::-1])

    payload: dict[str, Any] = {
        "n": int(len(y_true)),
        "n_pos": int(np.sum(y_true == 1)),
        "n_neg": int(np.sum(y_true == 0)),
        "roc_auc": round(roc_auc, 4),
        "roc_auc_ci95": roc_ci95,
        "pr_auc": round(pr_auc, 4),
        "threshold": round(thr, 4),
        "mcc": round(mcc, 4),
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "roc_curve": {"fpr": fpr_s, "tpr": tpr_s},
        "pr_curve": {"recall": rec_s, "precision": prec_s},
    }
    if include_calibration:
        payload["brier_score"] = round(float(brier_score_loss(y_true, scores)), 4)
        payload["ece"] = expected_calibration_error(y_true, scores)
    return payload


def evaluate_b3db(path: Path) -> dict[str, Any]:
    """Evaluate BBB permeability gating against B3DB (Meng et al., Sci. Data 2021)."""
    df = pd.read_csv(path, sep="\t")
    bridge = AdmetBridge(prefer_ml=False)
    ys: list[int] = []
    scores: list[float] = []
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
        scores.append(float(bridge.predict(std).access_factors["bbb_permeability"]))

    metrics = _compute_binary_metrics(np.array(ys), np.array(scores))
    metrics["skipped_invalid_or_ood"] = skipped
    metrics["source"] = "B3DB (Meng et al., Sci. Data 2021)"
    return metrics


def evaluate_tdc_target(
    path: Path,
    target_symbol: str,
    registry: QsarModelRegistry,
) -> dict[str, Any]:
    """Evaluate a calibrated QSAR target classifier against an external TDC cohort."""
    df = pd.read_csv(path, sep="\t")
    records: list[tuple[int, float, float, bool, float]] = []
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
            )
        )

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
            ys, ps, decision_threshold=thr, include_calibration=True
        )

    return {
        "target": target_symbol,
        "skipped_invalid_or_ood": skipped,
        "cohorts": cohorts,
    }


def evaluate_tdc_dili(path: Path) -> dict[str, Any]:
    """Evaluate holistic organ-liver score vs. Pfizer 3/75 heuristic on TDC DILI."""
    df = pd.read_csv(path, sep="\t")
    engine = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False))
    ys: list[int] = []
    liver_on: list[float] = []
    liver_no_met: list[float] = []
    hep_375: list[float] = []
    skipped = 0

    for idx, (smi, lbl) in enumerate(zip(df["Drug"], df["Y"])):
        try:
            std = standardize_smiles(str(smi))
        except InvalidSmilesError:
            skipped += 1
            continue
        if not std.applicability_domain["in_domain"]:
            skipped += 1
            continue
        res_on = engine.evaluate([(f"DILI_{idx}", std.canonical_smiles)], simulate_metabolites=True)
        res_off = engine.evaluate([(f"DILI_{idx}", std.canonical_smiles)], simulate_metabolites=False)
        ys.append(int(lbl))
        liver_on.append(float(res_on["organs"]["organ-liver"]["score"]))
        liver_no_met.append(float(res_off["organs"]["organ-liver"]["score"]))
        hep_375.append(float(res_on["compounds"][0]["admet"]["hepatotoxicity_risk"]))

    y_arr = np.array(ys, dtype=np.int32)
    full_metrics = _compute_binary_metrics(y_arr, np.array(liver_on))
    no_met_metrics = _compute_binary_metrics(y_arr, np.array(liver_no_met))
    pfizer_metrics = _compute_binary_metrics(y_arr, np.array(hep_375))
    return {
        "skipped_invalid_or_ood": skipped,
        "organ_liver_full": full_metrics,
        "organ_liver_no_metabolism": {
            "roc_auc": no_met_metrics["roc_auc"],
            "pr_auc": no_met_metrics["pr_auc"],
        },
        "pfizer_3_75_heuristic": {
            "roc_auc": pfizer_metrics["roc_auc"],
            "pr_auc": pfizer_metrics["pr_auc"],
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
    metrics = _compute_binary_metrics(y_arr, s_arr, decision_threshold=0.01)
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ADMETify large-scale external clinical benchmarks.")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args()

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
