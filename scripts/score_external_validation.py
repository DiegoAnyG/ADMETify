#!/usr/bin/env python3
"""Score an external / third-party laboratory prospective validation CSV against ADMETify.

Enforces pre-specified training-CV thresholds (no tuning on external data), performs
training-overlap leakage auditing (max_train_tanimoto >= 0.999), stratifies metrics by
Applicability Domain tier, and evaluates both binary classification and continuous pIC50
prediction (including empirical 90% PI coverage).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    matthews_corrcoef,
    mean_absolute_error,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.chemistry import InvalidSmilesError, standardize_smiles  # noqa: E402
from core.mixture_engine import ENGINE_VERSION  # noqa: E402
from core.qsar import (  # noqa: E402
    QsarModelRegistry,
    QsarPic50Registry,
    bootstrap_binary_metrics_ci,
    bootstrap_regression_metrics_ci,
    expected_calibration_error,
)

REQUIRED_COLUMNS = ("compound_id", "smiles", "target")


def _parse_optional_int(val: Any) -> int | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    v = int(float(s))
    if v not in (0, 1):
        raise ValueError(f"experimental_label must be 0 or 1, got {val!r}")
    return v


def _parse_optional_float(val: Any) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    v = float(s)
    if not math.isfinite(v) or v <= 0.0:
        raise ValueError(f"experimental_ic50_uM must be finite and > 0, got {val!r}")
    return v


def _score_binary_subset(
    rows: list[dict[str, Any]],
    threshold: float,
    *,
    min_n_ci: int,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0, "status": "empty"}
    y = np.array([int(r["experimental_label"]) for r in rows], dtype=np.int32)
    p = np.array([float(r["pred_prob"]) for r in rows], dtype=np.float64)
    preds = (p >= float(threshold)).astype(np.int32)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    out: dict[str, Any] = {
        "n": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "threshold": round(float(threshold), 4),
        "brier_score": round(float(brier_score_loss(y, p)), 4),
    }
    if n_pos == 0 or n_neg == 0:
        out["status"] = "single_class"
        out["accuracy"] = round(float(np.mean(preds == y)), 4)
        return out
    out["status"] = "evaluated"
    out["roc_auc"] = round(float(roc_auc_score(y, p)), 4)
    out["pr_auc"] = round(float(average_precision_score(y, p)), 4)
    out["mcc"] = round(float(matthews_corrcoef(y, preds)) if len(np.unique(preds)) > 1 else 0.0, 4)
    out["sensitivity"] = round(float(recall_score(y, preds, pos_label=1, zero_division=0)), 4)
    out["specificity"] = round(float(recall_score(y, preds, pos_label=0, zero_division=0)), 4)
    out["ece"] = round(float(expected_calibration_error(y, p)), 4)
    if n >= min_n_ci:
        cis = bootstrap_binary_metrics_ci(
            y, p, threshold, preds=preds, n_bootstrap=n_bootstrap, seed=seed, include_calibration=True
        )
        out.update(cis)
    return out


def _score_regression_subset(
    rows: list[dict[str, Any]],
    *,
    min_n_ci: int,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0, "status": "empty"}
    y = np.array([float(r["experimental_pic50"]) for r in rows], dtype=np.float64)
    p = np.array([float(r["pred_pic50"]) for r in rows], dtype=np.float64)
    covered = [
        1
        for r in rows
        if r.get("pic50_interval_90")
        and float(r["pic50_interval_90"][0]) <= float(r["experimental_pic50"]) <= float(r["pic50_interval_90"][1])
    ]
    out: dict[str, Any] = {
        "n": n,
        "rmse": round(float(root_mean_squared_error(y, p)), 4),
        "mae": round(float(mean_absolute_error(y, p)), 4),
        "empirical_pi90_coverage": round(float(len(covered) / n), 4) if n else None,
        "status": "evaluated" if n >= 3 else "insufficient_n",
    }
    if n >= 3 and np.std(y) > 1e-12:
        out["r2"] = round(float(r2_score(y, p)), 4)
        rho = float(spearmanr(y, p).statistic)
        out["spearman"] = round(0.0 if np.isnan(rho) else rho, 4)
    if n >= min_n_ci:
        out.update(bootstrap_regression_metrics_ci(y, p, n_bootstrap=n_bootstrap, seed=seed))
    return out


def score_validation_csv(
    input_path: Path,
    *,
    min_n_ci: int = 10,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    cls_reg = QsarModelRegistry.load()
    pic50_reg = QsarPic50Registry.load()
    if cls_reg is None:
        raise RuntimeError("Missing models/qsar_inhibitors.joblib")

    with input_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError("Input CSV has no header row.")
        missing = [c for c in REQUIRED_COLUMNS if c not in reader.fieldnames]
        if missing:
            raise ValueError(f"Input CSV missing required columns: {missing}")
        raw_rows = list(reader)

    scored_records: list[dict[str, Any]] = []
    skipped_rows: list[dict[str, str]] = []
    overlap_count = 0

    for row_idx, raw in enumerate(raw_rows, start=2):
        cid = str(raw.get("compound_id", "")).strip()
        smi = str(raw.get("smiles", "")).strip()
        target = str(raw.get("target", "")).strip()
        if not cid or not smi or not target:
            skipped_rows.append({"row": str(row_idx), "compound_id": cid, "reason": "missing_required_field"})
            continue
        try:
            std = standardize_smiles(smi)
        except InvalidSmilesError as exc:
            skipped_rows.append({"row": str(row_idx), "compound_id": cid, "reason": f"invalid_smiles: {exc}"})
            continue
        if not std.applicability_domain.get("in_domain", False):
            skipped_rows.append({"row": str(row_idx), "compound_id": cid, "reason": "chemical_out_of_domain"})
            continue

        try:
            exp_label = _parse_optional_int(raw.get("experimental_label"))
            exp_ic50 = _parse_optional_float(raw.get("experimental_ic50_uM"))
        except ValueError as exc:
            skipped_rows.append({"row": str(row_idx), "compound_id": cid, "reason": str(exc)})
            continue

        cls_pred = cls_reg.predict_inhibitor_prob(target, std)
        reg_pred = pic50_reg.predict_pic50(target, std) if pic50_reg is not None else None
        if cls_pred is None and reg_pred is None:
            skipped_rows.append({"row": str(row_idx), "compound_id": cid, "reason": f"unsupported_target: {target}"})
            continue

        max_sim = float(cls_pred["max_train_tanimoto"]) if cls_pred else float(reg_pred["max_train_tanimoto"])
        is_overlap = max_sim >= 0.999
        if is_overlap:
            overlap_count += 1

        rec: dict[str, Any] = {
            "compound_id": cid,
            "target": target,
            "canonical_smiles": std.canonical_smiles,
            "experimental_label": exp_label,
            "experimental_ic50_uM": exp_ic50,
            "experimental_pic50": round(6.0 - math.log10(exp_ic50), 4) if exp_ic50 is not None else None,
            "max_train_tanimoto": round(max_sim, 4),
            "training_overlap_suspected": is_overlap,
            "ad_tier": cls_pred["ad_confidence_tier"] if cls_pred else reg_pred["ad_confidence_tier"],
            "pred_prob": cls_pred["probability"] if cls_pred else None,
            "threshold": cls_pred["threshold"] if cls_pred else None,
            "prob_interval_90": cls_pred.get("prob_interval_90") if cls_pred else None,
            "pred_pic50": reg_pred["pic50"] if reg_pred else None,
            "pic50_interval_90": reg_pred.get("pic50_interval_90") if reg_pred else None,
        }
        scored_records.append(rec)

    by_target: dict[str, Any] = {}
    targets = sorted({r["target"] for r in scored_records})
    for t in targets:
        t_rows = [r for r in scored_records if r["target"] == t]
        novel_rows = [r for r in t_rows if not r["training_overlap_suspected"]]
        bin_novel = [r for r in novel_rows if r["experimental_label"] is not None and r["pred_prob"] is not None]
        reg_novel = [r for r in novel_rows if r["experimental_pic50"] is not None and r["pred_pic50"] is not None]
        thr = float(cls_reg.models[t].get("threshold", 0.50)) if cls_reg.has_model(t) else 0.50

        ad_tiers: dict[str, Any] = {}
        for tier in ("high_confidence", "borderline_extrapolation", "out_of_domain"):
            sub = [r for r in bin_novel if r["ad_tier"] == tier]
            if sub:
                ad_tiers[tier] = _score_binary_subset(
                    sub, thr, min_n_ci=min_n_ci, n_bootstrap=n_bootstrap, seed=seed
                )

        by_target[t] = {
            "n_total": len(t_rows),
            "n_novel": len(novel_rows),
            "n_overlap_excluded": len(t_rows) - len(novel_rows),
            "binary_novel": _score_binary_subset(
                bin_novel, thr, min_n_ci=min_n_ci, n_bootstrap=n_bootstrap, seed=seed
            ),
            "binary_by_ad_tier": ad_tiers,
            "pic50_novel": _score_regression_subset(
                reg_novel, min_n_ci=min_n_ci, n_bootstrap=n_bootstrap, seed=seed
            ),
        }

    novel_bin_all = [
        r for r in scored_records if not r["training_overlap_suspected"] and r["experimental_label"] is not None and r["pred_prob"] is not None
    ]
    novel_reg_all = [
        r for r in scored_records if not r["training_overlap_suspected"] and r["experimental_pic50"] is not None and r["pred_pic50"] is not None
    ]

    return {
        "engine_version": ENGINE_VERSION,
        "input_file": str(input_path),
        "protocol_file": "docs/EXTERNAL_VALIDATION_PROTOCOL.md",
        "threshold_policy": "pre-specified training-CV threshold per target (no re-tuning)",
        "summary": {
            "n_input_rows": len(raw_rows),
            "n_scored": len(scored_records),
            "n_skipped": len(skipped_rows),
            "n_training_overlap_flagged": overlap_count,
            "n_novel_scored": len(scored_records) - overlap_count,
            "n_targets": len(targets),
            "overall_binary_novel": _score_binary_subset(
                novel_bin_all, 0.50, min_n_ci=min_n_ci, n_bootstrap=n_bootstrap, seed=seed
            )
            if novel_bin_all
            else {"n": 0, "status": "empty"},
            "overall_pic50_novel": _score_regression_subset(
                novel_reg_all, min_n_ci=min_n_ci, n_bootstrap=n_bootstrap, seed=seed
            )
            if novel_reg_all
            else {"n": 0, "status": "empty"},
        },
        "per_target": by_target,
        "skipped_rows": skipped_rows,
        "predictions": scored_records,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    s = report["summary"]
    lines = [
        "# ADMETify External Prospective Validation Report",
        "",
        f"- **Engine version:** `v{report['engine_version']}`",
        f"- **Input file:** `{report['input_file']}`",
        f"- **Rows scored:** `{s['n_scored']}/{s['n_input_rows']}` (`{s['n_skipped']}` skipped, `{s['n_training_overlap_flagged']}` flagged as training overlap `s_max >= 0.999`)",
        f"- **Threshold policy:** {report['threshold_policy']}",
        "",
        "## Per-Target Summary (Strictly Novel Pairs: `s_max < 0.999`)",
        "",
        "| Target | Novel n | Binary Status | ROC-AUC | MCC | Brier | pIC50 n | RMSE | 90% PI Cov. |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for t, d in report["per_target"].items():
        b = d["binary_novel"]
        r = d["pic50_novel"]
        auc = f"{b['roc_auc']:.4f}" if b.get("roc_auc") is not None else "—"
        mcc = f"{b['mcc']:.4f}" if b.get("mcc") is not None else "—"
        brier = f"{b['brier_score']:.4f}" if b.get("brier_score") is not None else "—"
        rmse = f"{r['rmse']:.4f}" if r.get("rmse") is not None else "—"
        cov = f"{r['empirical_pi90_coverage']*100:.1f}%" if r.get("empirical_pi90_coverage") is not None else "—"
        lines.append(
            f"| **{t}** | {d['n_novel']} | `{b.get('status', '—')}` | {auc} | {mcc} | {brier} | {r.get('n', 0)} | {rmse} | {cov} |"
        )
    if report["skipped_rows"]:
        lines.extend(["", "## Skipped Rows", ""])
        for sk in report["skipped_rows"][:50]:
            lines.append(f"- Row `{sk['row']}` (`{sk['compound_id']}`): {sk['reason']}")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Score an external lab validation CSV against ADMETify.")
    parser.add_argument("--input", type=Path, required=True, help="CSV matching docs/templates/external_validation_template.csv")
    parser.add_argument("--out-json", type=Path, required=True, help="Destination path for JSON audit report.")
    parser.add_argument("--out-md", type=Path, default=None, help="Optional destination path for Markdown report.")
    parser.add_argument("--min-n-ci", type=int, default=10, help="Minimum sample size before computing 95% bootstrap CIs.")
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    report = score_validation_csv(
        args.input, min_n_ci=args.min_n_ci, n_bootstrap=args.n_bootstrap, seed=args.seed
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote external validation JSON -> {args.out_json}")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(render_markdown_report(report), encoding="utf-8")
        print(f"Wrote external validation Markdown -> {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
