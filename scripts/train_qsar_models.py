"""Train scaffold-validated scikit-learn QSAR inhibitor models from ChEMBL caches."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.base import clone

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
    build_candidate_pipelines,
    featurize_compound,
    murcko_scaffold_smiles,
    scaffold_group_cv_evaluate,
)

DEFAULT_CACHE_DIR = Path("/tmp/anthrax_qsar")
DEFAULT_SUBGRAPH_PATH = ROOT / "data" / "enzymes_subgraph.json"
DEFAULT_CLINICAL_CONTROLS = ROOT / "benchmarks" / "clinical_controls.json"
DEFAULT_CHEMBL_INACTIVES = ROOT / "benchmarks" / "chembl_inactives.json"


def collect_forbidden_benchmark_smiles(
    clinical_path: Path = DEFAULT_CLINICAL_CONTROLS,
    inactives_path: Path = DEFAULT_CHEMBL_INACTIVES,
) -> set[str]:
    """Collect every canonical SMILES in benchmark files so zero leakage is guaranteed."""
    forbidden: set[str] = set()
    if clinical_path.exists():
        data = json.loads(clinical_path.read_text(encoding="utf-8"))
        for item in data.get("single_positives", []):
            forbidden.add(standardize_smiles(item["smiles"], name=item["name"]).canonical_smiles)
        for mix in data.get("mixture_positives", []):
            for cmpd in mix.get("compounds", []):
                forbidden.add(standardize_smiles(cmpd["smiles"], name=cmpd["name"]).canonical_smiles)
        for item in data.get("negative_controls", []):
            forbidden.add(standardize_smiles(item["smiles"], name=item["name"]).canonical_smiles)
        pair = data.get("bbb_differential_pair", {})
        for key in ("cns_positive", "peripheral_control"):
            if key in pair:
                forbidden.add(standardize_smiles(pair[key]["smiles"], name=pair[key]["name"]).canonical_smiles)

    if inactives_path.exists():
        inact = json.loads(inactives_path.read_text(encoding="utf-8"))
        for item in inact.get("inactives", []):
            forbidden.add(standardize_smiles(item["smiles"], name=item["name"]).canonical_smiles)

    return forbidden


def _extract_unique_compounds(
    records: list[dict[str, Any]],
    *,
    is_active: bool,
    forbidden_smiles: set[str],
) -> dict[str, StandardizedCompound]:
    unique: dict[str, StandardizedCompound] = {}
    for rec in records:
        smiles = rec.get("canonical_smiles")
        if not smiles:
            continue
        relation = str(rec.get("standard_relation", "")).strip()
        if is_active:
            if relation not in ("=", "<", "<="):
                continue
            try:
                pchembl = float(rec.get("pchembl_value"))
            except (TypeError, ValueError):
                continue
            if pchembl < 6.0:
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
        if std.canonical_smiles in forbidden_smiles:
            continue
        if std.canonical_smiles not in unique:
            unique[std.canonical_smiles] = std

    return unique


def train_all_models(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    subgraph_path: Path = DEFAULT_SUBGRAPH_PATH,
    model_out: Path = DEFAULT_QSAR_MODEL_PATH,
    metrics_out: Path = DEFAULT_QSAR_METRICS_PATH,
) -> dict[str, Any]:
    """Train per-enzyme QSAR inhibitor classifiers with strict zero benchmark leakage."""
    subgraph = json.loads(subgraph_path.read_text(encoding="utf-8"))
    forbidden_smiles = collect_forbidden_benchmark_smiles()

    trained_models: dict[str, dict[str, Any]] = {}
    metrics_report: dict[str, Any] = {
        "curation_date": "2026-12-13",
        "data_source": "ChEMBL Database (IC50 actives pChEMBL >= 6.0; IC50 inactives >= 30,000 nM)",
        "validation_method": "Bemis-Murcko scaffold GroupKFold (5-fold max, zero scaffold overlap)",
        "zero_benchmark_leakage_enforced": True,
        "forbidden_benchmark_compounds_count": len(forbidden_smiles),
        "enzymes": {},
    }

    for enz in subgraph["enzymes"]:
        symbol = enz["symbol"]
        target_id = enz["target_chembl_id"]
        act_path = cache_dir / f"act_{symbol}.json"
        inact_path = cache_dir / f"inact_{symbol}.json"
        if not act_path.exists() or not inact_path.exists():
            metrics_report["enzymes"][symbol] = {
                "status": "skipped_missing_cache",
                "target_chembl_id": target_id,
            }
            continue

        act_records = json.loads(act_path.read_text(encoding="utf-8")).get("activities", [])
        inact_records = json.loads(inact_path.read_text(encoding="utf-8")).get("activities", [])

        actives = _extract_unique_compounds(act_records, is_active=True, forbidden_smiles=forbidden_smiles)
        inactives = _extract_unique_compounds(inact_records, is_active=False, forbidden_smiles=forbidden_smiles)

        # Exclude any structure showing conflicting active & inactive measurements.
        ambiguous = set(actives.keys()) & set(inactives.keys())
        for smi in ambiguous:
            actives.pop(smi, None)
            inactives.pop(smi, None)

        if len(actives) < MIN_CLASS_SAMPLES or len(inactives) < MIN_CLASS_SAMPLES:
            metrics_report["enzymes"][symbol] = {
                "status": "skipped_insufficient_samples",
                "target_chembl_id": target_id,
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
            key=lambda name: (cv_results[name]["roc_auc"], cv_results[name]["pr_auc"], name),
        )
        winner_pipeline = clone(build_candidate_pipelines()[winner_name])
        winner_pipeline.fit(X, labels)

        trained_models[symbol] = {
            "pipeline": winner_pipeline,
            "model_type": winner_name,
            "threshold": DEFAULT_QSAR_THRESHOLD,
            "scaffold_cv_metrics": cv_results[winner_name],
            "n_actives": len(actives),
            "n_inactives": len(inactives),
            "n_unique_scaffolds": len(set(scaffolds)),
            "target_chembl_id": target_id,
            "train_fps_bin": [c.fingerprint.ToBinary() for c in compounds],
        }

        metrics_report["enzymes"][symbol] = {
            "status": "trained",
            "target_chembl_id": target_id,
            "n_actives": len(actives),
            "n_inactives": len(inactives),
            "n_ambiguous_excluded": len(ambiguous),
            "n_unique_scaffolds": len(set(scaffolds)),
            "winning_model": winner_name,
            "candidates": cv_results,
        }

    trained_aucs = [
        info["candidates"][info["winning_model"]]["roc_auc"]
        for info in metrics_report["enzymes"].values()
        if info.get("status") == "trained"
    ]
    metrics_report["summary"] = {
        "trained_enzymes_count": len(trained_models),
        "total_enzymes": len(subgraph["enzymes"]),
        "mean_scaffold_cv_roc_auc": round(float(np.mean(trained_aucs)), 4) if trained_aucs else 0.0,
    }

    registry = QsarModelRegistry(models=trained_models, metadata=metrics_report["summary"])
    saved_path = registry.save(model_out)
    metrics_report["summary"]["bundle_size_mb"] = round(saved_path.stat().st_size / (1024 * 1024), 3)

    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.write_text(json.dumps(metrics_report, indent=2) + "\n", encoding="utf-8")
    return metrics_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Anthrax ChEMBL QSAR inhibitor models.")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = parser.parse_args()
    report = train_all_models(cache_dir=args.cache_dir)
    print(json.dumps(report["summary"], indent=2))
    for sym, info in report["enzymes"].items():
        if info["status"] == "trained":
            w = info["winning_model"]
            m = info["candidates"][w]
            print(
                f"  {sym:8s} | act={info['n_actives']:3d} inact={info['n_inactives']:3d} "
                f"scaf={info['n_unique_scaffolds']:3d} | {w:13s} | "
                f"AUC={m['roc_auc']:.3f} PR={m['pr_auc']:.3f} "
                f"Sens={m['sensitivity']:.3f} Spec={m['specificity']:.3f}"
            )
        else:
            print(f"  {sym:8s} | {info['status']} ({info.get('n_actives', 0)}/{info.get('n_inactives', 0)})")


if __name__ == "__main__":
    main()
