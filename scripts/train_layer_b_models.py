#!/usr/bin/env python3
"""Train scaffold-validated, zero-leakage Layer B systemic & genotoxicity models (LD50, AMES, ClinTox)."""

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
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    matthews_corrcoef,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.chemistry import (  # noqa: E402
    DEFAULT_MORGAN_BITS,
    InvalidSmilesError,
    StandardizedCompound,
    standardize_smiles,
)
from core.qsar import (  # noqa: E402
    DESCRIPTOR_KEYS,
    compute_descriptor_bounds,
    featurize_compound,
    murcko_scaffold_smiles,
    select_optimal_threshold,
)

DEFAULT_CACHE_DIR = Path("/tmp/admetify_layer_b_tdc")
DEFAULT_LAYER_B_MODEL_PATH = ROOT / "models" / "layer_b_toxicity.joblib"
DEFAULT_LAYER_B_METRICS_PATH = ROOT / "models" / "layer_b_metrics.json"

TDC_LAYER_B_URLS: dict[str, str] = {
    "ld50_zhu.tab": "https://dataverse.harvard.edu/api/access/datafile/4267146",
    "ames.tab": "https://dataverse.harvard.edu/api/access/datafile/4259564",
    "clintox.tab": "https://dataverse.harvard.edu/api/access/datafile/4259572",
}


def _flat_canonical_smiles(std: StandardizedCompound) -> str:
    return Chem.MolToSmiles(std.mol, isomericSmiles=False, canonical=True)


def collect_forbidden_benchmark_smiles() -> set[str]:
    """Exclude clinical_controls and chembl_inactives from Layer B training for zero benchmark leakage."""
    forbidden: set[str] = set()

    def _add(smiles: str, name: str | None = None) -> None:
        std = standardize_smiles(smiles, name=name)
        forbidden.add(std.canonical_smiles)
        forbidden.add(_flat_canonical_smiles(std))

    clinical_path = ROOT / "benchmarks" / "clinical_controls.json"
    if clinical_path.exists():
        data = json.loads(clinical_path.read_text(encoding="utf-8"))
        for item in data.get("single_positives", []):
            _add(item["smiles"], item["name"])
        for mix in data.get("mixture_positives", []):
            for cmpd in mix.get("compounds", []):
                _add(cmpd["smiles"], cmpd["name"])
        for item in data.get("negative_controls", []):
            _add(item["smiles"], item["name"])
        pair = data.get("bbb_differential_pair", {})
        for key in ("cns_positive", "peripheral_control"):
            if key in pair:
                _add(pair[key]["smiles"], pair[key]["name"])
        for item in data.get("phase1_metabolism_controls", []):
            _add(item["smiles"], item["name"])

    inact_path = ROOT / "benchmarks" / "chembl_inactives.json"
    if inact_path.exists():
        inact = json.loads(inact_path.read_text(encoding="utf-8"))
        for item in inact.get("inactives", []):
            _add(item["smiles"], item["name"])

    return forbidden


def ensure_tdc_files(cache_dir: Path) -> dict[str, Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for fname, url in TDC_LAYER_B_URLS.items():
        dest = cache_dir / fname
        if not dest.exists():
            req = urllib.request.Request(url, headers={"User-Agent": "ADMETify-LayerB/2.0"})
            with urllib.request.urlopen(req, timeout=90) as resp:
                dest.write_bytes(resp.read())
        paths[fname] = dest
    return paths


def load_tdc_table(
    path: Path,
    forbidden: set[str],
    *,
    is_regression: bool,
) -> tuple[np.ndarray, np.ndarray, list[str], list[StandardizedCompound]]:
    df = pd.read_csv(path, sep="\t")
    smiles_col = "Drug" if "Drug" in df.columns else df.columns[1]
    y_col = "Y" if "Y" in df.columns else df.columns[-1]

    seen: dict[str, tuple[StandardizedCompound, list[float]]] = {}
    for smi, yv in zip(df[smiles_col], df[y_col]):
        if not isinstance(smi, str) or pd.isna(yv):
            continue
        try:
            std = standardize_smiles(smi)
        except InvalidSmilesError:
            continue
        if not std.applicability_domain.get("in_domain", False):
            continue
        if std.canonical_smiles in forbidden or _flat_canonical_smiles(std) in forbidden:
            continue
        if std.canonical_smiles not in seen:
            seen[std.canonical_smiles] = (std, [float(yv)])
        else:
            seen[std.canonical_smiles][1].append(float(yv))

    cmpds: list[StandardizedCompound] = []
    ys: list[float] = []
    for smi in sorted(seen.keys()):
        std, vals = seen[smi]
        cmpds.append(std)
        if is_regression:
            ys.append(float(np.median(vals)))
        else:
            ys.append(1.0 if np.mean(vals) >= 0.5 else 0.0)

    X = np.vstack([featurize_compound(c) for c in cmpds]).astype(np.float32)
    y_arr = np.array(ys, dtype=np.float32 if is_regression else np.int32)
    scaffs = [murcko_scaffold_smiles(c) for c in cmpds]
    return X, y_arr, scaffs, cmpds


def _make_preprocessor() -> ColumnTransformer:
    n_fp = DEFAULT_MORGAN_BITS
    n_total = n_fp + len(DESCRIPTOR_KEYS)
    return ColumnTransformer(
        transformers=[
            ("fp", "passthrough", slice(0, n_fp)),
            ("desc", StandardScaler(), slice(n_fp, n_total)),
        ]
    )


def _train_calibrated_classifier(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    scaffolds: list[str],
    cmpds: list[StandardizedCompound],
) -> tuple[dict[str, Any], dict[str, Any]]:
    gkf = GroupKFold(n_splits=5)
    cands = {
        "logistic_l2": Pipeline(
            [
                ("prep", _make_preprocessor()),
                ("clf", LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=42)),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("prep", _make_preprocessor()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=120,
                        max_depth=14,
                        min_samples_leaf=3,
                        class_weight="balanced_subsample",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    cv_summary: dict[str, dict[str, float]] = {}
    for cand_name, base_pipe in cands.items():
        oof_probs = np.zeros(len(y), dtype=np.float64)
        for tr, te in gkf.split(X, y, groups=scaffolds):
            inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
            cal = CalibratedClassifierCV(clone(base_pipe), method="sigmoid", cv=inner)
            cal.fit(X[tr], y[tr])
            oof_probs[te] = cal.predict_proba(X[te])[:, 1]
        roc = float(roc_auc_score(y, oof_probs))
        pr = float(average_precision_score(y, oof_probs))
        brier = float(brier_score_loss(y, oof_probs))
        thr = float(select_optimal_threshold(y, oof_probs, min_threshold=0.25, max_threshold=0.75))
        preds = (oof_probs >= thr).astype(int)
        mcc = float(matthews_corrcoef(y, preds)) if len(np.unique(preds)) > 1 else 0.0
        cv_summary[cand_name] = {
            "roc_auc": round(roc, 4),
            "pr_auc": round(pr, 4),
            "brier_score": round(brier, 4),
            "optimal_threshold": round(thr, 3),
            "mcc": round(mcc, 4),
        }

    winner = max(cv_summary.keys(), key=lambda m: (cv_summary[m]["roc_auc"], -cv_summary[m]["brier_score"], m))
    inner_final = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    final_cal = CalibratedClassifierCV(clone(cands[winner]), method="sigmoid", cv=inner_final)
    final_cal.fit(X, y)

    entry = {
        "task_type": "classification",
        "model_type": winner,
        "calibration_method": "sigmoid",
        "pipeline": final_cal,
        "threshold": float(cv_summary[winner]["optimal_threshold"]),
        "scaffold_cv_metrics": cv_summary[winner],
        "n_total": int(len(y)),
        "n_positives": int(np.sum(y == 1)),
        "n_unique_scaffolds": len(set(scaffolds)),
        "descriptor_bounds": compute_descriptor_bounds(cmpds),
        "train_fps_bin": [c.fingerprint.ToBinary() for c in cmpds],
    }
    report = {
        "task_type": "classification",
        "n_total": int(len(y)),
        "n_positives": int(np.sum(y == 1)),
        "n_unique_scaffolds": len(set(scaffolds)),
        "winning_model": winner,
        "candidates": cv_summary,
    }
    print(f"[Layer B] {name:10s} n={len(y):4d} pos={int(np.sum(y==1)):4d} | {winner:13s} | {cv_summary[winner]}", flush=True)
    return entry, report


def _train_regressor(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    scaffolds: list[str],
    cmpds: list[StandardizedCompound],
) -> tuple[dict[str, Any], dict[str, Any]]:
    gkf = GroupKFold(n_splits=5)
    cands = {
        "ridge": Pipeline([("prep", _make_preprocessor()), ("reg", Ridge(alpha=15.0, random_state=42))]),
        "rf_regressor": Pipeline(
            [
                ("prep", _make_preprocessor()),
                (
                    "reg",
                    RandomForestRegressor(
                        n_estimators=120,
                        max_depth=14,
                        min_samples_leaf=3,
                        max_features="sqrt",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    cv_summary: dict[str, dict[str, float]] = {}
    for cand_name, base_pipe in cands.items():
        oof = np.zeros_like(y, dtype=np.float64)
        for tr, te in gkf.split(X, y, groups=scaffolds):
            est = clone(base_pipe)
            est.fit(X[tr], y[tr])
            oof[te] = est.predict(X[te])
        rho = float(spearmanr(y, oof).statistic)
        cv_summary[cand_name] = {
            "r2": round(float(r2_score(y, oof)), 4),
            "rmse": round(float(root_mean_squared_error(y, oof)), 4),
            "mae": round(float(mean_absolute_error(y, oof)), 4),
            "spearman": round(0.0 if math.isnan(rho) else rho, 4),
        }

    winner = max(cv_summary.keys(), key=lambda m: (cv_summary[m]["r2"], -cv_summary[m]["rmse"], m))
    final_pipe = clone(cands[winner])
    final_pipe.fit(X, y)

    entry = {
        "task_type": "regression",
        "model_type": winner,
        "pipeline": final_pipe,
        "scaffold_cv_metrics": cv_summary[winner],
        "n_total": int(len(y)),
        "n_unique_scaffolds": len(set(scaffolds)),
        "descriptor_bounds": compute_descriptor_bounds(cmpds),
        "train_fps_bin": [c.fingerprint.ToBinary() for c in cmpds],
    }
    report = {
        "task_type": "regression",
        "n_total": int(len(y)),
        "n_unique_scaffolds": len(set(scaffolds)),
        "winning_model": winner,
        "candidates": cv_summary,
    }
    print(f"[Layer B] {name:10s} n={len(y):4d}          | {winner:13s} | {cv_summary[winner]}", flush=True)
    return entry, report


def train_layer_b_models(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    model_out: Path = DEFAULT_LAYER_B_MODEL_PATH,
    metrics_out: Path = DEFAULT_LAYER_B_METRICS_PATH,
) -> dict[str, Any]:
    forbidden = collect_forbidden_benchmark_smiles()
    paths = ensure_tdc_files(cache_dir)
    print(f"[Layer B] Zero-leakage forbidden benchmark SMILES excluded: {len(forbidden)}", flush=True)

    models: dict[str, dict[str, Any]] = {}
    endpoints_report: dict[str, Any] = {}

    X_ld, y_ld, sc_ld, cmpds_ld = load_tdc_table(paths["ld50_zhu.tab"], forbidden, is_regression=True)
    models["ld50_zhu"], endpoints_report["ld50_zhu"] = _train_regressor("ld50_zhu", X_ld, y_ld, sc_ld, cmpds_ld)

    X_am, y_am, sc_am, cmpds_am = load_tdc_table(paths["ames.tab"], forbidden, is_regression=False)
    models["ames"], endpoints_report["ames"] = _train_calibrated_classifier("ames", X_am, y_am, sc_am, cmpds_am)

    X_cl, y_cl, sc_cl, cmpds_cl = load_tdc_table(paths["clintox.tab"], forbidden, is_regression=False)
    models["clintox"], endpoints_report["clintox"] = _train_calibrated_classifier("clintox", X_cl, y_cl, sc_cl, cmpds_cl)

    report = {
        "data_source": "Therapeutics Data Commons (TDC): LD50_Zhu (acute rat oral -log10 mol/kg), AMES (Hansen mutagenicity), ClinTox (FDA clinical toxicity)",
        "validation_method": "Bemis-Murcko scaffold GroupKFold (5-fold, zero scaffold overlap)",
        "zero_benchmark_leakage_enforced": True,
        "forbidden_smiles_count": len(forbidden),
        "endpoints": endpoints_report,
    }

    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"models": models, "metadata": {"zero_leakage": True, "endpoints": sorted(models.keys())}}, model_out, compress=3)
    metrics_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved Layer B toxicity bundle -> {model_out}", flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Train zero-leakage Layer B systemic toxicity models.")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = parser.parse_args()
    train_layer_b_models(cache_dir=args.cache_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
