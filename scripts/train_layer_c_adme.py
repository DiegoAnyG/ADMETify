#!/usr/bin/env python3
"""Train zero-leakage Layer C quantitative ADME regressors (TDC open benchmarks).

Endpoints:
  - solubility_aqsoldb      (AqSolDB aqueous solubility, log10 mol/L)
  - caco2_wang              (Caco-2 permeability, log10 cm/s)
  - ppbr_az                 (Human plasma protein binding, %)
  - clearance_hepatocyte_az (Human hepatocyte CLint, trained in log10(CLint + 1) space)

Uses true outer 5-fold x inner 3-fold Bemis-Murcko scaffold CV across 4 distinct model
families: ridge, rf_regressor, grad_boost_reg, mlp_reg.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.request
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.adme_layer import DEFAULT_LAYER_C_METRICS_PATH, DEFAULT_LAYER_C_MODEL_PATH  # noqa: E402
from core.chemistry import InvalidSmilesError, StandardizedCompound, standardize_smiles  # noqa: E402
from core.qsar import (  # noqa: E402
    bootstrap_regression_metrics_ci,
    build_regressor_pipelines,
    compute_descriptor_bounds,
    featurize_compound,
    murcko_scaffold_smiles,
)
from scripts.train_pic50_models import collect_forbidden_smiles  # noqa: E402

DEFAULT_CACHE_DIR = Path("/tmp/admetify_layer_c_tdc")
MAX_STORED_FPS = 3000
COMPLEX_MODEL_MARGIN = 0.015  # R^2 gain over ridge required to adopt a heavier model

TDC_LAYER_C_ENDPOINTS: dict[str, dict[str, Any]] = {
    "solubility_aqsoldb": {
        "file": "solubility_aqsoldb.tab",
        "url": "https://dataverse.harvard.edu/api/access/datafile/4259610",
        "transform": "identity",
        "unit": "log10(mol/L)",
    },
    "caco2_wang": {
        "file": "caco2_wang.tab",
        "url": "https://dataverse.harvard.edu/api/access/datafile/4259569",
        "transform": "identity",
        "unit": "log10(cm/s)",
    },
    "ppbr_az": {
        "file": "ppbr_az.tab",
        "url": "https://dataverse.harvard.edu/api/access/datafile/4259599",
        "transform": "identity",
        "unit": "%",
    },
    "clearance_hepatocyte_az": {
        "file": "clearance_hepatocyte_az.tab",
        "url": "https://dataverse.harvard.edu/api/access/datafile/4266187",
        "transform": "log10_plus1",
        "unit": "uL/min/10^6 cells",
    },
}


def _flat(std: StandardizedCompound) -> str:
    return Chem.MolToSmiles(std.mol, isomericSmiles=False, canonical=True)


def _select_diverse_fps(cmpds: list[StandardizedCompound], scaffolds: list[str], max_keep: int) -> list[bytes]:
    if len(cmpds) <= max_keep:
        return [c.fingerprint.ToBinary() for c in cmpds]
    by_scaf: dict[str, list[StandardizedCompound]] = {}
    for c, sc in zip(cmpds, scaffolds):
        by_scaf.setdefault(sc, []).append(c)
    scaf_keys = sorted(by_scaf.keys())
    selected: list[bytes] = []
    depth = 0
    while len(selected) < max_keep:
        added = False
        for sk in scaf_keys:
            bucket = by_scaf[sk]
            if depth < len(bucket):
                selected.append(bucket[depth].fingerprint.ToBinary())
                added = True
                if len(selected) >= max_keep:
                    break
        if not added:
            break
        depth += 1
    return selected


def ensure_layer_c_files(cache_dir: Path) -> dict[str, Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for key, spec in TDC_LAYER_C_ENDPOINTS.items():
        dest = cache_dir / spec["file"]
        if not dest.exists():
            req = urllib.request.Request(spec["url"], headers={"User-Agent": "ADMETify-LayerC/3.0"})
            with urllib.request.urlopen(req, timeout=90) as resp:
                dest.write_bytes(resp.read())
        paths[key] = dest
    return paths


def load_endpoint_table(
    path: Path,
    forbidden: set[str],
    transform: str,
) -> tuple[np.ndarray, np.ndarray, list[str], list[StandardizedCompound]]:
    df = pd.read_csv(path, sep="\t")
    smiles_col = "Drug" if "Drug" in df.columns else df.columns[1]
    y_col = "Y" if "Y" in df.columns else df.columns[-1]

    seen: dict[str, tuple[StandardizedCompound, list[float]]] = {}
    for smi, yv in zip(df[smiles_col], df[y_col]):
        if not isinstance(smi, str) or pd.isna(yv):
            continue
        try:
            y_float = float(yv)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(y_float):
            continue
        try:
            std = standardize_smiles(smi)
        except InvalidSmilesError:
            continue
        if not std.applicability_domain.get("in_domain", False):
            continue
        if std.canonical_smiles in forbidden or _flat(std) in forbidden:
            continue
        if std.canonical_smiles not in seen:
            seen[std.canonical_smiles] = (std, [y_float])
        else:
            seen[std.canonical_smiles][1].append(y_float)

    cmpds: list[StandardizedCompound] = []
    ys: list[float] = []
    scaffs: list[str] = []
    for smi in sorted(seen.keys()):
        std, vals = seen[smi]
        med = float(np.median(vals))
        if transform == "log10_plus1":
            med = float(math.log10(max(0.0, med) + 1.0))
        cmpds.append(std)
        ys.append(med)
        scaffs.append(murcko_scaffold_smiles(std))

    X = np.vstack([featurize_compound(c) for c in cmpds]).astype(np.float32)
    return X, np.asarray(ys, dtype=np.float32), scaffs, cmpds


def evaluate_and_fit_endpoint(
    key: str,
    X: np.ndarray,
    y: np.ndarray,
    scaffolds: list[str],
    cmpds: list[StandardizedCompound],
    *,
    unit: str,
    transform: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    groups = np.asarray(scaffolds)
    cands = build_regressor_pipelines(include_phase3=True)
    cand_names = tuple(cands.keys())
    outer_gkf = GroupKFold(n_splits=5)

    # First evaluate every candidate family cleanly on outer 5-fold scaffold CV
    cand_oof: dict[str, np.ndarray] = {m: np.zeros(len(y), dtype=np.float64) for m in cand_names}
    cand_metrics: dict[str, dict[str, Any]] = {}
    for m_name in cand_names:
        for tr, te in outer_gkf.split(X, y, groups=groups):
            est = clone(cands[m_name])
            est.fit(X[tr], y[tr])
            cand_oof[m_name][te] = est.predict(X[te])
        oof = cand_oof[m_name]
        rho = float(spearmanr(y, oof).statistic)
        cis = bootstrap_regression_metrics_ci(y, oof, n_bootstrap=1000, seed=42)
        abs_err = np.abs(y - oof)
        cand_metrics[m_name] = {
            "r2": round(float(r2_score(y, oof)), 4),
            "rmse": round(float(root_mean_squared_error(y, oof)), 4),
            "mae": round(float(mean_absolute_error(y, oof)), 4),
            "spearman": round(0.0 if math.isnan(rho) else rho, 4),
            "oof_residual_q90": round(float(np.percentile(abs_err, 90)), 4),
            **cis,
        }

    # Select winning family with Ridge-first parsimony margin (keep bundle light unless real gain)
    ridge_r2 = cand_metrics["ridge"]["r2"]
    best_other = max(
        (m for m in cand_names if m != "ridge"),
        key=lambda m: (cand_metrics[m]["r2"], -cand_metrics[m]["rmse"], m),
    )
    if cand_metrics[best_other]["r2"] >= ridge_r2 + COMPLEX_MODEL_MARGIN:
        winner = best_other
    else:
        winner = "ridge"

    # Also compute true nested outer 5x3 R2/RMSE/q90 for transparency (selection strictly in inner folds)
    nested_oof = np.zeros(len(y), dtype=np.float64)
    fold_winners: list[str] = []
    for tr, te in outer_gkf.split(X, y, groups=groups):
        inner_gkf = GroupKFold(n_splits=3)
        inner_r2: dict[str, float] = {}
        for m_name in cand_names:
            ioof = np.zeros(len(tr), dtype=np.float64)
            for itr, iva in inner_gkf.split(X[tr], y[tr], groups=groups[tr]):
                est = clone(cands[m_name])
                est.fit(X[tr][itr], y[tr][itr])
                ioof[iva] = est.predict(X[tr][iva])
            inner_r2[m_name] = float(r2_score(y[tr], ioof))
        bo = max((m for m in cand_names if m != "ridge"), key=lambda m: inner_r2[m])
        fw = bo if inner_r2[bo] >= inner_r2["ridge"] + COMPLEX_MODEL_MARGIN else "ridge"
        fold_winners.append(fw)
        est_out = clone(cands[fw])
        est_out.fit(X[tr], y[tr])
        nested_oof[te] = est_out.predict(X[te])

    nested_rho = float(spearmanr(y, nested_oof).statistic)
    nested_q90 = float(np.percentile(np.abs(y - nested_oof), 90))
    nested_cis = bootstrap_regression_metrics_ci(y, nested_oof, n_bootstrap=1000, seed=42)
    nested_metrics = {
        "r2": round(float(r2_score(y, nested_oof)), 4),
        "rmse": round(float(root_mean_squared_error(y, nested_oof)), 4),
        "mae": round(float(mean_absolute_error(y, nested_oof)), 4),
        "spearman": round(0.0 if math.isnan(nested_rho) else nested_rho, 4),
        "oof_residual_q90": round(nested_q90, 4),
        "fold_winners": fold_winners,
        **nested_cis,
    }

    final_pipe = clone(cands[winner])
    final_pipe.fit(X, y)

    entry = {
        "task_type": "regression",
        "model_type": winner,
        "unit": unit,
        "transform": transform,
        "pipeline": final_pipe,
        "scaffold_cv_metrics": cand_metrics[winner],
        "nested_cv_metrics": nested_metrics,
        "oof_residual_q90": nested_metrics["oof_residual_q90"],
        "n_total": int(len(y)),
        "n_unique_scaffolds": len(set(scaffolds)),
        "descriptor_bounds": compute_descriptor_bounds(cmpds),
        "train_fps_bin": _select_diverse_fps(cmpds, scaffolds, MAX_STORED_FPS),
    }
    report = {
        "task_type": "regression",
        "unit": unit,
        "transform": transform,
        "n_total": int(len(y)),
        "n_unique_scaffolds": len(set(scaffolds)),
        "n_stored_ad_fps": len(entry["train_fps_bin"]),
        "winning_model": winner,
        "nested_cv_metrics": nested_metrics,
        "candidates": cand_metrics,
    }
    print(
        f"[Layer C] {key:24s} n={len(y):5d} | winner={winner:14s} | "
        f"NestR2={nested_metrics['r2']:.4f} {nested_metrics['r2_ci95']} "
        f"RMSE={nested_metrics['rmse']:.4f} rho={nested_metrics['spearman']:.4f} q90={nested_q90:.3f}",
        flush=True,
    )
    return entry, report


def main() -> int:
    parser = argparse.ArgumentParser(description="Train zero-leakage Layer C quantitative ADME models.")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--model-out", type=Path, default=DEFAULT_LAYER_C_MODEL_PATH)
    parser.add_argument("--metrics-out", type=Path, default=DEFAULT_LAYER_C_METRICS_PATH)
    args = parser.parse_args()

    forbidden = collect_forbidden_smiles()
    paths = ensure_layer_c_files(args.cache_dir)
    print(f"[Layer C] Zero-leakage forbidden SMILES excluded: {len(forbidden)}", flush=True)

    models: dict[str, dict[str, Any]] = {}
    endpoints_report: dict[str, Any] = {}
    for key, spec in TDC_LAYER_C_ENDPOINTS.items():
        X, y, scaffs, cmpds = load_endpoint_table(paths[key], forbidden, spec["transform"])
        models[key], endpoints_report[key] = evaluate_and_fit_endpoint(
            key, X, y, scaffs, cmpds, unit=spec["unit"], transform=spec["transform"]
        )

    report = {
        "data_source": "Therapeutics Data Commons (TDC): Solubility_AqSolDB, Caco2_Wang, PPBR_AZ, Clearance_Hepatocyte_AZ",
        "validation_method": "Nested Bemis-Murcko scaffold GroupKFold (outer 5-fold x inner 3-fold, 4 model families)",
        "model_families": ["ridge", "rf_regressor", "grad_boost_reg", "mlp_reg"],
        "complex_model_r2_margin": COMPLEX_MODEL_MARGIN,
        "zero_benchmark_leakage_enforced": True,
        "forbidden_smiles_count": len(forbidden),
        "endpoints": endpoints_report,
    }
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"models": models, "metadata": {"zero_leakage": True, "endpoints": sorted(models.keys())}},
        args.model_out,
        compress=3,
    )
    args.metrics_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    size_mb = args.model_out.stat().st_size / (1024 * 1024)
    print(f"Saved Layer C ADME bundle ({size_mb:.2f} MB) -> {args.model_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
