#!/usr/bin/env python3
"""Train 20 zero-leakage Bowes et al. (2012) QSAR classifiers and merge into models/qsar_inhibitors.joblib.

Preserves the 14 verified core ADME/Tox classifiers untouched and appends 20 scaffold-validated,
Platt-calibrated Bowes safety pharmacology classifiers (active pChEMBL >= 6.0 vs inactive >= 10 uM,
106 forbidden benchmark/combination SMILES excluded).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from rdkit import Chem
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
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
    DEFAULT_QSAR_METRICS_PATH,
    DEFAULT_QSAR_MODEL_PATH,
    DESCRIPTOR_KEYS,
    MIN_CLASS_SAMPLES,
    QsarModelRegistry,
    compute_descriptor_bounds,
    featurize_compound,
    murcko_scaffold_smiles,
    scaffold_group_cv_evaluate,
)
from scripts.curate_bowes_expansion import BOWES_TARGETS, CACHE_DIR as BOWES_CACHE_DIR  # noqa: E402
from scripts.train_pic50_models import (  # noqa: E402
    DEFAULT_CACHE_DIR as PIC50_CACHE_DIR,
    collect_forbidden_smiles,
)

SUBGRAPH_PATH = ROOT / "data" / "enzymes_subgraph.json"
MAX_ACTIVES_PER_TARGET = 1200
MAX_INACTIVES_PER_TARGET = 1200
MAX_ACTIVE_TO_INACTIVE_RATIO = 2.0  # Cap active:inactive ratio to prevent Platt prior inflation
RF_ADVANTAGE_MARGIN = 0.02  # Only pay RF memory cost when scaffold-CV ROC-AUC gain >= 0.02


def _balance_actives_by_scaffold(
    actives: dict[str, StandardizedCompound],
    max_keep: int,
) -> dict[str, StandardizedCompound]:
    """Select up to max_keep actives maximizing Bemis-Murcko scaffold diversity deterministically."""
    if len(actives) <= max_keep:
        return actives
    by_scaf: dict[str, list[tuple[str, StandardizedCompound]]] = {}
    for smi in sorted(actives.keys()):
        cmpd = actives[smi]
        scaf = murcko_scaffold_smiles(cmpd)
        by_scaf.setdefault(scaf, []).append((smi, cmpd))
    selected: dict[str, StandardizedCompound] = {}
    # Round-robin across unique scaffolds so chemical space coverage stays maximal.
    scaf_keys = sorted(by_scaf.keys())
    depth = 0
    while len(selected) < max_keep:
        added_any = False
        for sk in scaf_keys:
            bucket = by_scaf[sk]
            if depth < len(bucket):
                smi, cmpd = bucket[depth]
                selected[smi] = cmpd
                added_any = True
                if len(selected) >= max_keep:
                    break
        if not added_any:
            break
        depth += 1
    return selected


def _flat(std: StandardizedCompound) -> str:
    return Chem.MolToSmiles(std.mol, isomericSmiles=False, canonical=True)


def _extract_bowes_actives(
    rows: list[dict[str, Any]],
    min_pchembl: float,
    forbidden: set[str],
) -> dict[str, StandardizedCompound]:
    unique: dict[str, StandardizedCompound] = {}
    for rec in rows:
        smi = rec.get("canonical_smiles")
        if not smi:
            continue
        try:
            pval = float(rec.get("pchembl_value"))
        except (TypeError, ValueError):
            continue
        if pval < min_pchembl:
            continue
        try:
            std = standardize_smiles(smi)
        except InvalidSmilesError:
            continue
        if not std.applicability_domain.get("in_domain", False):
            continue
        if std.canonical_smiles in forbidden or _flat(std) in forbidden:
            continue
        if std.canonical_smiles not in unique:
            unique[std.canonical_smiles] = std
            if len(unique) >= MAX_ACTIVES_PER_TARGET:
                break
    return unique


def _extract_bowes_inactives(
    rows30: list[dict[str, Any]],
    rows10: list[dict[str, Any]],
    forbidden: set[str],
) -> dict[str, StandardizedCompound]:
    """Prioritize >= 30 uM confirmed inactives, supplementing with >= 10 uM (Bowes cutoff)."""
    unique: dict[str, StandardizedCompound] = {}
    for rec in list(rows30) + list(rows10):
        smi = rec.get("canonical_smiles")
        if not smi:
            continue
        rel = str(rec.get("standard_relation", "")).strip()
        if rel not in ("=", ">", ">="):
            continue
        try:
            val_nm = float(rec.get("standard_value"))
        except (TypeError, ValueError):
            continue
        if val_nm < 10000.0:
            continue
        try:
            std = standardize_smiles(smi)
        except InvalidSmilesError:
            continue
        if not std.applicability_domain.get("in_domain", False):
            continue
        if std.canonical_smiles in forbidden or _flat(std) in forbidden:
            continue
        if std.canonical_smiles not in unique:
            unique[std.canonical_smiles] = std
            if len(unique) >= MAX_INACTIVES_PER_TARGET:
                break
    return unique


def _build_compact_calibrated(model_type: str, cv_folds: int = 3) -> CalibratedClassifierCV:
    n_fp = DEFAULT_MORGAN_BITS
    n_total = n_fp + len(DESCRIPTOR_KEYS)
    preprocessor = ColumnTransformer(
        transformers=[
            ("fp", "passthrough", slice(0, n_fp)),
            ("desc", StandardScaler(), slice(n_fp, n_total)),
        ]
    )
    if model_type == "logistic_l2":
        est = Pipeline(
            [
                ("prep", clone(preprocessor)),
                (
                    "clf",
                    LogisticRegression(
                        C=0.5,
                        max_iter=1000,
                        class_weight="balanced",
                        solver="lbfgs",
                        random_state=42,
                    ),
                ),
            ]
        )
    elif model_type == "random_forest":
        est = Pipeline(
            [
                ("prep", clone(preprocessor)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=100,
                        max_depth=14,
                        min_samples_leaf=3,
                        max_features="sqrt",
                        class_weight="balanced_subsample",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")
    return CalibratedClassifierCV(estimator=est, method="sigmoid", cv=cv_folds)


def main() -> None:
    forbidden = collect_forbidden_smiles()
    subgraph = json.loads(SUBGRAPH_PATH.read_text(encoding="utf-8"))
    existing_bundle = joblib.load(DEFAULT_QSAR_MODEL_PATH)
    existing_metrics = json.loads(DEFAULT_QSAR_METRICS_PATH.read_text(encoding="utf-8"))

    trained_models: dict[str, dict[str, Any]] = dict(existing_bundle["models"])
    enzymes_metrics: dict[str, Any] = dict(existing_metrics["enzymes"])

    print(
        f"Loaded {len(trained_models)} existing core QSAR models; "
        f"training {len(BOWES_TARGETS)} Bowes targets (forbidden={len(forbidden)}).",
        flush=True,
    )

    for spec in BOWES_TARGETS:
        sym = spec["symbol"]
        tid = spec["target_chembl_id"]
        act_rows = json.loads((PIC50_CACHE_DIR / f"{sym}_act_3k.json").read_text(encoding="utf-8"))
        inact30_rows = json.loads((PIC50_CACHE_DIR / f"{sym}_inact_1k.json").read_text(encoding="utf-8"))
        inact10_rows = json.loads((BOWES_CACHE_DIR / sym / "inact_10uM.json").read_text(encoding="utf-8"))

        raw_inactives = _extract_bowes_inactives(inact30_rows, inact10_rows, forbidden)

        active_cutoff = 6.0
        actives: dict[str, StandardizedCompound] = {}
        inactives: dict[str, StandardizedCompound] = {}
        ambiguous: set[str] = set()
        for cutoff in (6.0, 5.5):
            active_cutoff = cutoff
            cand_act = _extract_bowes_actives(act_rows, cutoff, forbidden)
            cand_inact = dict(raw_inactives)
            ambiguous = set(cand_act.keys()) & set(cand_inact.keys())
            for smi in ambiguous:
                cand_act.pop(smi, None)
                cand_inact.pop(smi, None)
            actives = cand_act
            inactives = cand_inact
            if len(actives) >= MIN_CLASS_SAMPLES:
                break

        if len(actives) < MIN_CLASS_SAMPLES or len(inactives) < MIN_CLASS_SAMPLES:
            print(f"  [SKIP] {sym:9s} act={len(actives)} inact={len(inactives)}", flush=True)
            enzymes_metrics[sym] = {
                "status": "skipped_insufficient_samples",
                "target_chembl_id": tid,
                "n_actives": len(actives),
                "n_inactives": len(inactives),
            }
            continue

        max_balanced_actives = min(
            MAX_ACTIVES_PER_TARGET,
            max(MIN_CLASS_SAMPLES, int(MAX_ACTIVE_TO_INACTIVE_RATIO * len(inactives))),
        )
        actives = _balance_actives_by_scaffold(actives, max_balanced_actives)

        compounds = list(actives.values()) + list(inactives.values())
        labels = np.array([1] * len(actives) + [0] * len(inactives), dtype=np.int32)
        scaffolds = [murcko_scaffold_smiles(c) for c in compounds]
        X = np.vstack([featurize_compound(c) for c in compounds]).astype(np.float32)

        cv_results = scaffold_group_cv_evaluate(X, labels, scaffolds, n_splits=5)
        lr_auc = cv_results["logistic_l2"]["roc_auc"]
        rf_auc = cv_results["random_forest"]["roc_auc"]
        winner_name = "random_forest" if (rf_auc - lr_auc) >= RF_ADVANTAGE_MARGIN else "logistic_l2"

        winner_pipeline = _build_compact_calibrated(winner_name, cv_folds=3)
        winner_pipeline.fit(X, labels)

        trained_models[sym] = {
            "pipeline": winner_pipeline,
            "model_type": winner_name,
            "calibration_method": "sigmoid",
            "active_pchembl_cutoff": active_cutoff,
            "threshold": float(cv_results[winner_name]["optimal_threshold"]),
            "scaffold_cv_metrics": cv_results[winner_name],
            "n_actives": len(actives),
            "n_inactives": len(inactives),
            "n_unique_scaffolds": len(set(scaffolds)),
            "target_chembl_id": tid,
            "descriptor_bounds": compute_descriptor_bounds(compounds),
            "train_fps_bin": [c.fingerprint.ToBinary() for c in compounds],
        }
        enzymes_metrics[sym] = {
            "status": "trained",
            "panel_tier": "bowes_safety_pharmacology",
            "target_chembl_id": tid,
            "active_pchembl_cutoff": active_cutoff,
            "inactive_cutoff_nM": 10000,
            "n_actives": len(actives),
            "n_inactives": len(inactives),
            "n_ambiguous_excluded": len(ambiguous),
            "n_unique_scaffolds": len(set(scaffolds)),
            "winning_model": winner_name,
            "candidates": cv_results,
        }
        m = cv_results[winner_name]
        print(
            f"  [OK]   {sym:9s} act={len(actives):4d} inact={len(inactives):4d} "
            f"scaf={len(set(scaffolds)):4d} | {winner_name:13s} | "
            f"AUC={m['roc_auc']:.3f} PR={m['pr_auc']:.3f} Brier={m['brier_score']:.3f} "
            f"ECE={m['ece']:.3f} Thr={m['optimal_threshold']:.2f} MCC={m['mcc']:.3f}",
            flush=True,
        )

    trained_winners = [
        info["candidates"][info["winning_model"]]
        for info in enzymes_metrics.values()
        if info.get("status") == "trained"
    ]
    summary = {
        "trained_enzymes_count": len(trained_models),
        "total_enzymes": len(subgraph["enzymes"]),
        "mean_scaffold_cv_roc_auc": round(float(np.mean([m["roc_auc"] for m in trained_winners])), 4),
        "mean_brier_score": round(float(np.mean([m["brier_score"] for m in trained_winners])), 4),
        "mean_ece": round(float(np.mean([m["ece"] for m in trained_winners])), 4),
        "mean_nested_mcc": round(float(np.mean([m["mcc"] for m in trained_winners])), 4),
        "mean_fixed_050_mcc": round(float(np.mean([m["fixed_050_mcc"] for m in trained_winners])), 4),
        "mean_nested_sensitivity": round(float(np.mean([m["sensitivity"] for m in trained_winners])), 4),
        "mean_fixed_050_sensitivity": round(
            float(np.mean([m["fixed_050_sensitivity"] for m in trained_winners])), 4
        ),
    }

    registry = QsarModelRegistry(models=trained_models, metadata=summary)
    saved_path = registry.save(DEFAULT_QSAR_MODEL_PATH)
    size_mb = round(saved_path.stat().st_size / (1024 * 1024), 3)
    summary["bundle_size_mb"] = size_mb

    existing_metrics["curation_date"] = "2026-12-15"
    existing_metrics["forbidden_benchmark_smiles_count"] = len(forbidden)
    existing_metrics["enzymes"] = enzymes_metrics
    existing_metrics["summary"] = summary
    DEFAULT_QSAR_METRICS_PATH.write_text(json.dumps(existing_metrics, indent=2) + "\n", encoding="utf-8")

    print(f"\nSaved {len(trained_models)} QSAR models ({size_mb:.2f} MB) -> {saved_path}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
