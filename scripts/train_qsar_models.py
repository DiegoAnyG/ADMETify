"""Train calibrated, scaffold-validated ChEMBL QSAR inhibitor models."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.chemistry import InvalidSmilesError, StandardizedCompound, standardize_smiles  # noqa: E402
from core.qsar import (  # noqa: E402
    DEFAULT_QSAR_METRICS_PATH,
    DEFAULT_QSAR_MODEL_PATH,
    DEFAULT_QSAR_THRESHOLD,
    MIN_CLASS_SAMPLES,
    QsarModelRegistry,
    build_calibrated_pipeline,
    compute_descriptor_bounds,
    featurize_compound,
    murcko_scaffold_smiles,
    scaffold_group_cv_evaluate,
)

DEFAULT_CACHE_DIR = Path("/tmp/admetify_qsar_v2")
DEFAULT_SUBGRAPH_PATH = ROOT / "data" / "enzymes_subgraph.json"
DEFAULT_CLINICAL_CONTROLS = ROOT / "benchmarks" / "clinical_controls.json"
DEFAULT_CHEMBL_INACTIVES = ROOT / "benchmarks" / "chembl_inactives.json"


def _flat_canonical_smiles(std: StandardizedCompound) -> str:
    return Chem.MolToSmiles(std.mol, isomericSmiles=False, canonical=True)


def collect_forbidden_benchmark_smiles(
    clinical_path: Path = DEFAULT_CLINICAL_CONTROLS,
    inactives_path: Path = DEFAULT_CHEMBL_INACTIVES,
) -> set[str]:
    """Collect both isomeric and flat 2D canonical SMILES from benchmarks for zero leakage."""
    forbidden: set[str] = set()

    def _add(smiles: str, name: str | None = None) -> None:
        std = standardize_smiles(smiles, name=name)
        forbidden.add(std.canonical_smiles)
        forbidden.add(_flat_canonical_smiles(std))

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

    if inactives_path.exists():
        inact = json.loads(inactives_path.read_text(encoding="utf-8"))
        for item in inact.get("inactives", []):
            _add(item["smiles"], item["name"])

    return forbidden


def _extract_unique_compounds(
    records: list[dict[str, Any]],
    *,
    is_active: bool,
    min_pchembl: float,
    forbidden_smiles: set[str],
) -> dict[str, StandardizedCompound]:
    unique: dict[str, StandardizedCompound] = {}
    for rec in records:
        smiles = rec.get("canonical_smiles")
        if not smiles:
            continue
        std_type = str(rec.get("standard_type", "")).strip()
        if std_type not in ("IC50", "Ki"):
            continue
        relation = str(rec.get("standard_relation", "")).strip()
        if is_active:
            if relation not in ("=", "<", "<="):
                continue
            try:
                pchembl = float(rec.get("pchembl_value"))
            except (TypeError, ValueError):
                continue
            if pchembl < min_pchembl:
                continue
        else:
            if relation not in ("=", ">", ">="):
                continue
            norm_nm = rec.get("normalized_value_nM")
            if norm_nm is None or float(norm_nm) < 30000.0:
                continue

        label = str(rec.get("molecule_pref_name") or rec.get("molecule_chembl_id") or "").strip()
        try:
            std = standardize_smiles(smiles, name=label or None)
        except InvalidSmilesError:
            continue

        if not std.applicability_domain.get("in_domain", False):
            continue
        if std.canonical_smiles in forbidden_smiles or _flat_canonical_smiles(std) in forbidden_smiles:
            continue
        if std.canonical_smiles not in unique:
            unique[std.canonical_smiles] = std

    return unique


def _load_paginated_records(cache_dir: Path, prefix: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(cache_dir.glob(f"{prefix}*.json")):
        records.extend(json.loads(path.read_text(encoding="utf-8")).get("activities", []))
    return records


def train_all_models(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    subgraph_path: Path = DEFAULT_SUBGRAPH_PATH,
    model_out: Path = DEFAULT_QSAR_MODEL_PATH,
    metrics_out: Path = DEFAULT_QSAR_METRICS_PATH,
) -> dict[str, Any]:
    """Train calibrated per-enzyme QSAR inhibitor classifiers with zero benchmark leakage."""
    subgraph = json.loads(subgraph_path.read_text(encoding="utf-8"))
    forbidden_smiles = collect_forbidden_benchmark_smiles()

    trained_models: dict[str, dict[str, Any]] = {}
    metrics_report: dict[str, Any] = {
        "curation_date": "2026-12-13",
        "data_source": (
            "ChEMBL Database (paginated IC50/Ki actives pChEMBL >= 6.0, or >= 5.5 / 5.0 fallback "
            "for sparse targets; IC50/Ki inactives >= 30,000 nM)"
        ),
        "calibration_method": "sigmoid",
        "chiral_fingerprints": True,
        "feature_dim": 2058,
        "threshold_selection_method": "nested_oof_mcc_clamped_0.20_0.70",
        "validation_method": "Bemis-Murcko scaffold GroupKFold (5-fold max, zero scaffold overlap)",
        "zero_benchmark_leakage_enforced": True,
        "stereoisomer_leakage_excluded": True,
        "forbidden_benchmark_smiles_count": len(forbidden_smiles),
        "enzymes": {},
    }

    for enz in subgraph["enzymes"]:
        symbol = enz["symbol"]
        target_id = enz["target_chembl_id"]

        act_records = _load_paginated_records(cache_dir, f"act_{symbol}")
        inact_records = _load_paginated_records(cache_dir, f"inact_{symbol}")
        if not act_records or not inact_records:
            metrics_report["enzymes"][symbol] = {
                "status": "skipped_missing_cache",
                "target_chembl_id": target_id,
            }
            continue

        raw_inactives = _extract_unique_compounds(
            inact_records,
            is_active=False,
            min_pchembl=6.0,
            forbidden_smiles=forbidden_smiles,
        )

        active_cutoff = 6.0
        actives: dict[str, StandardizedCompound] = {}
        inactives: dict[str, StandardizedCompound] = {}
        ambiguous: set[str] = set()
        for cutoff in (6.0, 5.5, 5.0):
            active_cutoff = cutoff
            cand_actives = _extract_unique_compounds(
                act_records,
                is_active=True,
                min_pchembl=active_cutoff,
                forbidden_smiles=forbidden_smiles,
            )
            cand_inactives = dict(raw_inactives)
            ambiguous = set(cand_actives.keys()) & set(cand_inactives.keys())
            for smi in ambiguous:
                cand_actives.pop(smi, None)
                cand_inactives.pop(smi, None)
            actives = cand_actives
            inactives = cand_inactives
            if len(actives) >= MIN_CLASS_SAMPLES:
                break

        if len(actives) < MIN_CLASS_SAMPLES or len(inactives) < MIN_CLASS_SAMPLES:
            metrics_report["enzymes"][symbol] = {
                "status": "skipped_insufficient_samples",
                "target_chembl_id": target_id,
                "active_pchembl_cutoff": active_cutoff,
                "n_actives": len(actives),
                "n_inactives": len(inactives),
                "min_required": MIN_CLASS_SAMPLES,
            }
            continue

        compounds = list(actives.values()) + list(inactives.values())
        labels = np.array([1] * len(actives) + [0] * len(inactives), dtype=np.int32)
        scaffolds = [murcko_scaffold_smiles(c) for c in compounds]
        X = np.vstack([featurize_compound(c) for c in compounds]).astype(np.float32)

        cv_results = scaffold_group_cv_evaluate(X, labels, scaffolds, n_splits=5)
        winner_name = max(
            cv_results.keys(),
            key=lambda name: (
                cv_results[name]["roc_auc"],
                -cv_results[name]["brier_score"],
                cv_results[name]["pr_auc"],
                name,
            ),
        )
        winner_pipeline = build_calibrated_pipeline(winner_name, cv_folds=3)
        winner_pipeline.fit(X, labels)

        trained_models[symbol] = {
            "pipeline": winner_pipeline,
            "model_type": winner_name,
            "calibration_method": "sigmoid",
            "active_pchembl_cutoff": active_cutoff,
            "threshold": float(cv_results[winner_name]["optimal_threshold"]),
            "scaffold_cv_metrics": cv_results[winner_name],
            "n_actives": len(actives),
            "n_inactives": len(inactives),
            "n_unique_scaffolds": len(set(scaffolds)),
            "target_chembl_id": target_id,
            "descriptor_bounds": compute_descriptor_bounds(compounds),
            "train_fps_bin": [c.fingerprint.ToBinary() for c in compounds],
        }

        metrics_report["enzymes"][symbol] = {
            "status": "trained",
            "target_chembl_id": target_id,
            "active_pchembl_cutoff": active_cutoff,
            "n_actives": len(actives),
            "n_inactives": len(inactives),
            "n_ambiguous_excluded": len(ambiguous),
            "n_unique_scaffolds": len(set(scaffolds)),
            "winning_model": winner_name,
            "candidates": cv_results,
        }

    trained_winners = [
        info["candidates"][info["winning_model"]]
        for info in metrics_report["enzymes"].values()
        if info.get("status") == "trained"
    ]
    trained_aucs = [m["roc_auc"] for m in trained_winners]
    trained_briers = [m["brier_score"] for m in trained_winners]
    trained_eces = [m["ece"] for m in trained_winners]
    trained_mccs = [m["mcc"] for m in trained_winners]
    trained_fixed_mccs = [m["fixed_050_mcc"] for m in trained_winners]
    trained_sens = [m["sensitivity"] for m in trained_winners]
    trained_fixed_sens = [m["fixed_050_sensitivity"] for m in trained_winners]
    metrics_report["summary"] = {
        "trained_enzymes_count": len(trained_models),
        "total_enzymes": len(subgraph["enzymes"]),
        "mean_scaffold_cv_roc_auc": round(float(np.mean(trained_aucs)), 4) if trained_aucs else 0.0,
        "mean_brier_score": round(float(np.mean(trained_briers)), 4) if trained_briers else 1.0,
        "mean_ece": round(float(np.mean(trained_eces)), 4) if trained_eces else 1.0,
        "mean_nested_mcc": round(float(np.mean(trained_mccs)), 4) if trained_mccs else 0.0,
        "mean_fixed_050_mcc": round(float(np.mean(trained_fixed_mccs)), 4) if trained_fixed_mccs else 0.0,
        "mean_nested_sensitivity": round(float(np.mean(trained_sens)), 4) if trained_sens else 0.0,
        "mean_fixed_050_sensitivity": round(float(np.mean(trained_fixed_sens)), 4) if trained_fixed_sens else 0.0,
    }

    registry = QsarModelRegistry(models=trained_models, metadata=metrics_report["summary"])
    saved_path = registry.save(model_out)
    metrics_report["summary"]["bundle_size_mb"] = round(saved_path.stat().st_size / (1024 * 1024), 3)

    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.write_text(json.dumps(metrics_report, indent=2) + "\n", encoding="utf-8")
    return metrics_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train calibrated ADMETify ChEMBL QSAR models.")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = parser.parse_args()
    report = train_all_models(cache_dir=args.cache_dir)
    print(json.dumps(report["summary"], indent=2))
    for sym, info in report["enzymes"].items():
        if info["status"] == "trained":
            w = info["winning_model"]
            m = info["candidates"][w]
            print(
                f"  {sym:8s} | pChEMBL>={info['active_pchembl_cutoff']:.1f} "
                f"act={info['n_actives']:3d} inact={info['n_inactives']:3d} "
                f"scaf={info['n_unique_scaffolds']:3d} | {w:13s} | "
                f"AUC={m['roc_auc']:.3f} Brier={m['brier_score']:.3f} ECE={m['ece']:.3f} "
                f"Thr={m['optimal_threshold']:.2f} "
                f"MCC={m['mcc']:.3f} (fix {m['fixed_050_mcc']:.3f}) "
                f"Sens={m['sensitivity']:.3f} Spec={m['specificity']:.3f}"
            )
        else:
            print(f"  {sym:8s} | {info['status']} ({info.get('n_actives', 0)}/{info.get('n_inactives', 0)})")


if __name__ == "__main__":
    main()
