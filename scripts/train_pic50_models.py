#!/usr/bin/env python3
"""Train scaffold-validated, zero-leakage ChEMBL pIC50 QSAR regressors for ADMETify v2.0."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from rdkit import Chem
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold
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
    featurize_compound,
    murcko_scaffold_smiles,
)

DEFAULT_CACHE_DIR = Path("/tmp/admetify_pic50_v2")
DEFAULT_SUBGRAPH_PATH = ROOT / "data" / "enzymes_subgraph.json"
DEFAULT_PIC50_MODEL_PATH = ROOT / "models" / "qsar_pic50.joblib"
DEFAULT_PIC50_METRICS_PATH = ROOT / "models" / "qsar_pic50_metrics.json"
MIN_REGRESSION_SAMPLES = 40
CENSORED_INACTIVE_PIC50 = 4.3  # 50 uM conservative floor for confirmed >= 30 uM inactives


def _flat_canonical_smiles(std: StandardizedCompound) -> str:
    return Chem.MolToSmiles(std.mol, isomericSmiles=False, canonical=True)


def collect_forbidden_smiles() -> set[str]:
    """Collect canonical and flat-2D SMILES across clinical controls, inactives, and 22-combo panel."""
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

    combo_path = ROOT / "benchmarks" / "clinical_combinations_panel.json"
    if combo_path.exists():
        combos = json.loads(combo_path.read_text(encoding="utf-8"))
        for reg in combos.get("regimens", []):
            for cmpd in reg.get("compounds", []):
                _add(cmpd["smiles"], cmpd["name"])

    return forbidden


def _fetch_json(url: str, retries: int = 3) -> dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"Accept": "application/json", "User-Agent": "ADMETify-pIC50/2.0"},
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_err = exc
            time.sleep(1.5 + attempt)
    raise RuntimeError(f"Failed ChEMBL request {url}: {last_err}")


def fetch_target_records(
    symbol: str,
    target_id: str,
    cache_dir: Path,
    max_exact_pages: int = 3,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Fetch up to 3,000 exact pChEMBL records + up to 1,000 right-censored inactives per target."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    act_path = cache_dir / f"{symbol}_act_3k.json"
    inact_path = cache_dir / f"{symbol}_inact_1k.json"

    if act_path.exists() and inact_path.exists():
        return (
            json.loads(act_path.read_text(encoding="utf-8")),
            json.loads(inact_path.read_text(encoding="utf-8")),
        )

    act_rows: list[dict[str, Any]] = []
    for page in range(max_exact_pages):
        offset = page * 1000
        url = (
            "https://www.ebi.ac.uk/chembl/api/data/activity.json"
            f"?target_chembl_id={target_id}&standard_type__in=IC50,Ki"
            f"&standard_relation==&pchembl_value__isnull=false&limit=1000&offset={offset}"
        )
        payload = _fetch_json(url)
        batch = payload.get("activities", [])
        act_rows.extend(batch)
        if not payload.get("page_meta", {}).get("next") or len(batch) < 1000:
            break

    inact_url = (
        "https://www.ebi.ac.uk/chembl/api/data/activity.json"
        f"?target_chembl_id={target_id}&standard_type__in=IC50,Ki"
        "&standard_relation__in=%3E,%3E%3D&standard_units=nM&standard_value__gte=30000&limit=1000"
    )
    inact_rows = _fetch_json(inact_url).get("activities", [])

    act_path.write_text(json.dumps(act_rows), encoding="utf-8")
    inact_path.write_text(json.dumps(inact_rows), encoding="utf-8")
    return act_rows, inact_rows


def prepare_dataset(
    act_rows: list[dict[str, Any]],
    inact_rows: list[dict[str, Any]],
    forbidden: set[str],
) -> tuple[list[StandardizedCompound], np.ndarray]:
    exact_by_smiles: dict[str, list[float]] = defaultdict(list)
    cmpd_by_smiles: dict[str, StandardizedCompound] = {}
    censored_smiles: set[str] = set()

    for rec in act_rows:
        smi = rec.get("canonical_smiles")
        if not smi:
            continue
        try:
            pval = float(rec.get("pchembl_value"))
        except (TypeError, ValueError):
            continue
        if not (2.0 <= pval <= 12.0):
            continue
        try:
            std = standardize_smiles(smi)
        except InvalidSmilesError:
            continue
        if not std.applicability_domain.get("in_domain", False):
            continue
        if std.canonical_smiles in forbidden or _flat_canonical_smiles(std) in forbidden:
            continue
        cmpd_by_smiles.setdefault(std.canonical_smiles, std)
        exact_by_smiles[std.canonical_smiles].append(pval)

    for rec in inact_rows:
        smi = rec.get("canonical_smiles")
        if not smi:
            continue
        try:
            std = standardize_smiles(smi)
        except InvalidSmilesError:
            continue
        if not std.applicability_domain.get("in_domain", False):
            continue
        if std.canonical_smiles in forbidden or _flat_canonical_smiles(std) in forbidden:
            continue
        cmpd_by_smiles.setdefault(std.canonical_smiles, std)
        censored_smiles.add(std.canonical_smiles)

    compounds: list[StandardizedCompound] = []
    targets: list[float] = []
    for smi in sorted(cmpd_by_smiles.keys()):
        if smi in exact_by_smiles:
            y_val = float(statistics.median(exact_by_smiles[smi]))
        elif smi in censored_smiles:
            y_val = CENSORED_INACTIVE_PIC50
        else:
            continue
        compounds.append(cmpd_by_smiles[smi])
        targets.append(y_val)

    return compounds, np.array(targets, dtype=np.float32)


def build_regressor_candidates() -> dict[str, Pipeline]:
    n_fp = DEFAULT_MORGAN_BITS
    n_total = n_fp + len(DESCRIPTOR_KEYS)
    preprocessor = ColumnTransformer(
        transformers=[
            ("fp", "passthrough", slice(0, n_fp)),
            ("desc", StandardScaler(), slice(n_fp, n_total)),
        ]
    )
    return {
        "ridge": Pipeline(
            [
                ("prep", clone(preprocessor)),
                ("reg", Ridge(alpha=15.0, random_state=42)),
            ]
        ),
        "rf_regressor": Pipeline(
            [
                ("prep", clone(preprocessor)),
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


def evaluate_scaffold_cv(
    X: np.ndarray,
    y: np.ndarray,
    scaffolds: list[str],
    n_splits: int = 5,
) -> dict[str, dict[str, float]]:
    k = min(n_splits, len(set(scaffolds)))
    gkf = GroupKFold(n_splits=k)
    candidates = build_regressor_candidates()
    results: dict[str, dict[str, float]] = {}

    for name, pipe in candidates.items():
        oof_pred = np.zeros_like(y, dtype=np.float64)
        for tr_idx, te_idx in gkf.split(X, y, groups=scaffolds):
            est = clone(pipe)
            est.fit(X[tr_idx], y[tr_idx])
            oof_pred[te_idx] = est.predict(X[te_idx])
        rho = float(spearmanr(y, oof_pred).statistic)
        results[name] = {
            "r2": round(float(r2_score(y, oof_pred)), 4),
            "rmse": round(float(root_mean_squared_error(y, oof_pred)), 4),
            "mae": round(float(mean_absolute_error(y, oof_pred)), 4),
            "spearman": round(0.0 if math.isnan(rho) else rho, 4),
        }
    return results


def train_all_pic50_models(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    model_out: Path = DEFAULT_PIC50_MODEL_PATH,
    metrics_out: Path = DEFAULT_PIC50_METRICS_PATH,
) -> dict[str, Any]:
    subgraph = json.loads(DEFAULT_SUBGRAPH_PATH.read_text(encoding="utf-8"))
    forbidden = collect_forbidden_smiles()
    print(f"[pIC50] Zero-leakage forbidden SMILES excluded: {len(forbidden)}", flush=True)

    trained_models: dict[str, dict[str, Any]] = {}
    report: dict[str, Any] = {
        "data_source": (
            "ChEMBL Database (up to 3,000 exact IC50/Ki pChEMBL records + up to 1,000 confirmed "
            "right-censored inactives >= 30,000 nM mapped to pIC50=4.3 per target)"
        ),
        "validation_method": "Bemis-Murcko scaffold GroupKFold (5-fold, zero scaffold overlap)",
        "zero_benchmark_leakage_enforced": True,
        "forbidden_smiles_count": len(forbidden),
        "targets": {},
    }

    for enz in subgraph["enzymes"]:
        sym = enz["symbol"]
        tid = enz["target_chembl_id"]
        act_rows, inact_rows = fetch_target_records(sym, tid, cache_dir=cache_dir)
        compounds, y = prepare_dataset(act_rows, inact_rows, forbidden)

        if len(compounds) < MIN_REGRESSION_SAMPLES:
            print(f"[SKIP] {sym:8s} ({tid}): n={len(compounds)} (< {MIN_REGRESSION_SAMPLES})", flush=True)
            report["targets"][sym] = {"status": "skipped_sparse", "target_chembl_id": tid, "n_total": len(compounds)}
            continue

        scaffolds = [murcko_scaffold_smiles(c) for c in compounds]
        X = np.vstack([featurize_compound(c) for c in compounds]).astype(np.float32)
        cv_res = evaluate_scaffold_cv(X, y, scaffolds, n_splits=5)
        winner = max(cv_res.keys(), key=lambda m: (cv_res[m]["r2"], -cv_res[m]["rmse"], m))

        final_pipe = clone(build_regressor_candidates()[winner])
        final_pipe.fit(X, y)

        n_exact = int(np.sum(y != CENSORED_INACTIVE_PIC50))
        n_cens = int(np.sum(y == CENSORED_INACTIVE_PIC50))
        trained_models[sym] = {
            "pipeline": final_pipe,
            "model_type": winner,
            "target_chembl_id": tid,
            "n_total": len(compounds),
            "n_exact": n_exact,
            "n_censored": n_cens,
            "n_unique_scaffolds": len(set(scaffolds)),
            "scaffold_cv_metrics": cv_res[winner],
        }
        report["targets"][sym] = {
            "status": "trained",
            "target_chembl_id": tid,
            "n_total": len(compounds),
            "n_exact": n_exact,
            "n_censored": n_cens,
            "n_unique_scaffolds": len(set(scaffolds)),
            "winning_model": winner,
            "candidates": cv_res,
        }
        wm = cv_res[winner]
        print(
            f"[OK]   {sym:8s} n={len(compounds):4d} (exact={n_exact:4d}, cens={n_cens:3d}) | "
            f"{winner:12s} | R2={wm['r2']:+.4f} RMSE={wm['rmse']:.4f} MAE={wm['mae']:.4f} rho={wm['spearman']:.4f}",
            flush=True,
        )

    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"models": trained_models, "metadata": {"zero_leakage": True, "n_targets": len(trained_models)}}, model_out, compress=3)
    metrics_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {len(trained_models)} pIC50 regressors -> {model_out}", flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Train zero-leakage ChEMBL pIC50 regressors.")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = parser.parse_args()
    train_all_pic50_models(cache_dir=args.cache_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
