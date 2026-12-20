#!/usr/bin/env python3
"""Run Phase 2 statistical validation for ADMETify:
  Study A: Full nested 5x3 Bemis-Murcko scaffold CV + per-target calibration curves (33 classifiers).
  Study B: Chronological temporal split validation (earliest document_year per compound).
  Study C: Left-censored Tobit regression (tobit_l2) vs anchored Ridge/RF (34 pIC50 targets).

Writes:
  - models/phase2_validation_report.json
  - benchmarks/results/per_target_calibration_curves.{png,svg}
  - benchmarks/results/phase2_validation_comparison.{png,svg}
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from rdkit import Chem  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    brier_score_loss,
    matthews_corrcoef,
    mean_absolute_error,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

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
    DEFAULT_QSAR_THRESHOLD,
    DESCRIPTOR_KEYS,
    MIN_CLASS_SAMPLES,
    bootstrap_binary_metrics_ci,
    bootstrap_regression_metrics_ci,
    build_candidate_pipelines,
    compute_calibration_curve,
    expected_calibration_error,
    featurize_compound,
    murcko_scaffold_smiles,
    nested_scaffold_cv_evaluate,
    select_optimal_threshold,
)
from core.tobit import (  # noqa: E402
    LeftCensoredTobitRegressor,
    censoring_violation_metrics,
    harrell_censored_c_index,
)
from scripts.curate_bowes_expansion import BOWES_TARGETS  # noqa: E402
from scripts.train_bowes_qsar import (  # noqa: E402
    MAX_ACTIVES_PER_TARGET,
    MAX_ACTIVE_TO_INACTIVE_RATIO,
    MAX_INACTIVES_PER_TARGET,
    RF_ADVANTAGE_MARGIN,
    _balance_actives_by_scaffold,
)
from scripts.train_pic50_models import (  # noqa: E402
    CENSORED_INACTIVE_PIC50,
    MIN_REGRESSION_SAMPLES,
    collect_forbidden_smiles,
)

DEFAULT_QSAR_CACHE_DIR = Path("/tmp/admetify_qsar_v3")
DEFAULT_PIC50_CACHE_DIR = Path("/tmp/admetify_pic50_v2")
DEFAULT_BOWES_CACHE_DIR = Path("/tmp/admetify_bowes_v21")
DEFAULT_SUBGRAPH_PATH = ROOT / "data" / "enzymes_subgraph.json"
DEFAULT_REPORT_PATH = ROOT / "models" / "phase2_validation_report.json"
DEFAULT_RESULTS_DIR = ROOT / "benchmarks" / "results"
TOBIT_ALPHAS = (5.0, 15.0, 50.0)


def _flat(std: StandardizedCompound) -> str:
    return Chem.MolToSmiles(std.mol, isomericSmiles=False, canonical=True)


def _parse_year(val: Any) -> int | None:
    if val is None:
        return None
    try:
        yr = int(val)
    except (TypeError, ValueError):
        return None
    return yr if 1950 <= yr <= 2030 else None


def _make_desc_scaler() -> ColumnTransformer:
    n_fp = DEFAULT_MORGAN_BITS
    n_total = n_fp + len(DESCRIPTOR_KEYS)
    return ColumnTransformer(
        transformers=[
            ("fp", "passthrough", slice(0, n_fp)),
            ("desc", StandardScaler(), slice(n_fp, n_total)),
        ]
    )


def _build_reg_pipe(kind: str, alpha: float = 15.0) -> Pipeline:
    prep = _make_desc_scaler()
    if kind == "ridge":
        return Pipeline([("prep", prep), ("reg", Ridge(alpha=alpha, random_state=42))])
    if kind == "rf_regressor":
        return Pipeline(
            [
                ("prep", prep),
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
        )
    if kind == "tobit_l2":
        return Pipeline([("prep", prep), ("reg", LeftCensoredTobitRegressor(alpha=alpha, max_iter=250))])
    raise ValueError(f"Unknown regressor kind: {kind}")


def _load_core_cls_dataset(
    symbol: str,
    qsar_cache: Path,
    forbidden: set[str],
    active_cutoff: float,
) -> tuple[list[StandardizedCompound], np.ndarray, list[int | None]]:
    act_recs: list[dict[str, Any]] = []
    inact_recs: list[dict[str, Any]] = []
    for p in sorted(qsar_cache.glob(f"act_{symbol}*.json")):
        act_recs.extend(json.loads(p.read_text(encoding="utf-8")).get("activities", []))
    for p in sorted(qsar_cache.glob(f"inact_{symbol}*.json")):
        inact_recs.extend(json.loads(p.read_text(encoding="utf-8")).get("activities", []))

    def _extract(recs: list[dict[str, Any]], is_active: bool) -> tuple[dict[str, StandardizedCompound], dict[str, list[int]]]:
        uniq: dict[str, StandardizedCompound] = {}
        years: dict[str, list[int]] = defaultdict(list)
        for rec in recs:
            smi = rec.get("canonical_smiles")
            if not smi:
                continue
            if str(rec.get("standard_type", "")).strip() not in ("IC50", "Ki"):
                continue
            rel = str(rec.get("standard_relation", "")).strip()
            if is_active:
                if rel not in ("=", "<", "<="):
                    continue
                try:
                    pval = float(rec.get("pchembl_value"))
                except (TypeError, ValueError):
                    continue
                if pval < active_cutoff:
                    continue
            else:
                if rel not in ("=", ">", ">="):
                    continue
                norm_nm = rec.get("normalized_value_nM")
                if norm_nm is None or float(norm_nm) < 30000.0:
                    continue
            try:
                std = standardize_smiles(smi)
            except InvalidSmilesError:
                continue
            if not std.applicability_domain.get("in_domain", False):
                continue
            if std.canonical_smiles in forbidden or _flat(std) in forbidden:
                continue
            uniq.setdefault(std.canonical_smiles, std)
            yr = _parse_year(rec.get("document_year"))
            if yr is not None:
                years[std.canonical_smiles].append(yr)
        return uniq, years

    act_u, act_y = _extract(act_recs, True)
    inact_u, inact_y = _extract(inact_recs, False)
    amb = set(act_u.keys()) & set(inact_u.keys())
    for smi in amb:
        act_u.pop(smi, None)
        inact_u.pop(smi, None)

    cmpds: list[StandardizedCompound] = []
    labels: list[int] = []
    doc_years: list[int | None] = []
    for smi, c in act_u.items():
        cmpds.append(c)
        labels.append(1)
        doc_years.append(min(act_y[smi]) if act_y[smi] else None)
    for smi, c in inact_u.items():
        cmpds.append(c)
        labels.append(0)
        doc_years.append(min(inact_y[smi]) if inact_y[smi] else None)
    return cmpds, np.asarray(labels, dtype=np.int32), doc_years


def _load_bowes_cls_dataset(
    symbol: str,
    pic50_cache: Path,
    bowes_cache: Path,
    forbidden: set[str],
    active_cutoff: float,
) -> tuple[list[StandardizedCompound], np.ndarray, list[int | None]]:
    act_rows = json.loads((pic50_cache / f"{symbol}_act_3k.json").read_text(encoding="utf-8"))
    inact30_rows = json.loads((pic50_cache / f"{symbol}_inact_1k.json").read_text(encoding="utf-8"))
    inact10_rows = json.loads((bowes_cache / symbol / "inact_10uM.json").read_text(encoding="utf-8"))

    inact_u: dict[str, StandardizedCompound] = {}
    inact_y: dict[str, list[int]] = defaultdict(list)
    for rec in list(inact30_rows) + list(inact10_rows):
        smi = rec.get("canonical_smiles")
        if not smi:
            continue
        if str(rec.get("standard_relation", "")).strip() not in ("=", ">", ">="):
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
        if std.canonical_smiles not in inact_u and len(inact_u) < MAX_INACTIVES_PER_TARGET:
            inact_u[std.canonical_smiles] = std
        if std.canonical_smiles in inact_u:
            yr = _parse_year(rec.get("document_year"))
            if yr is not None:
                inact_y[std.canonical_smiles].append(yr)

    act_u: dict[str, StandardizedCompound] = {}
    act_y: dict[str, list[int]] = defaultdict(list)
    for rec in act_rows:
        smi = rec.get("canonical_smiles")
        if not smi:
            continue
        try:
            pval = float(rec.get("pchembl_value"))
        except (TypeError, ValueError):
            continue
        if pval < active_cutoff:
            continue
        try:
            std = standardize_smiles(smi)
        except InvalidSmilesError:
            continue
        if not std.applicability_domain.get("in_domain", False):
            continue
        if std.canonical_smiles in forbidden or _flat(std) in forbidden:
            continue
        if std.canonical_smiles not in act_u and len(act_u) < MAX_ACTIVES_PER_TARGET:
            act_u[std.canonical_smiles] = std
        if std.canonical_smiles in act_u:
            yr = _parse_year(rec.get("document_year"))
            if yr is not None:
                act_y[std.canonical_smiles].append(yr)

    amb = set(act_u.keys()) & set(inact_u.keys())
    for smi in amb:
        act_u.pop(smi, None)
        inact_u.pop(smi, None)

    max_bal = min(
        MAX_ACTIVES_PER_TARGET,
        max(MIN_CLASS_SAMPLES, int(MAX_ACTIVE_TO_INACTIVE_RATIO * len(inact_u))),
    )
    act_u = _balance_actives_by_scaffold(act_u, max_bal)

    cmpds: list[StandardizedCompound] = []
    labels: list[int] = []
    doc_years: list[int | None] = []
    for smi, c in act_u.items():
        cmpds.append(c)
        labels.append(1)
        doc_years.append(min(act_y[smi]) if act_y[smi] else None)
    for smi, c in inact_u.items():
        cmpds.append(c)
        labels.append(0)
        doc_years.append(min(inact_y[smi]) if inact_y[smi] else None)
    return cmpds, np.asarray(labels, dtype=np.int32), doc_years


def _load_pic50_censored_dataset(
    symbol: str,
    pic50_cache: Path,
    forbidden: set[str],
) -> tuple[list[StandardizedCompound], np.ndarray, np.ndarray, np.ndarray, list[int | None]]:
    """Return compounds, y_anchored (4.3), y_tobit (true bound c_i), is_censored, earliest doc_year."""
    act_rows = json.loads((pic50_cache / f"{symbol}_act_3k.json").read_text(encoding="utf-8"))
    inact_rows = json.loads((pic50_cache / f"{symbol}_inact_1k.json").read_text(encoding="utf-8"))

    exact_by_smi: dict[str, list[float]] = defaultdict(list)
    bound_by_smi: dict[str, list[float]] = defaultdict(list)
    year_by_smi: dict[str, list[int]] = defaultdict(list)
    cmpd_by_smi: dict[str, StandardizedCompound] = {}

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
        if std.canonical_smiles in forbidden or _flat(std) in forbidden:
            continue
        cmpd_by_smi.setdefault(std.canonical_smiles, std)
        exact_by_smi[std.canonical_smiles].append(pval)
        yr = _parse_year(rec.get("document_year"))
        if yr is not None:
            year_by_smi[std.canonical_smiles].append(yr)

    for rec in inact_rows:
        smi = rec.get("canonical_smiles")
        if not smi:
            continue
        try:
            val_nm = float(rec.get("standard_value"))
        except (TypeError, ValueError):
            val_nm = 30000.0
        if val_nm <= 0.0:
            val_nm = 30000.0
        c_bound = max(2.0, min(6.0, 9.0 - math.log10(val_nm)))
        try:
            std = standardize_smiles(smi)
        except InvalidSmilesError:
            continue
        if not std.applicability_domain.get("in_domain", False):
            continue
        if std.canonical_smiles in forbidden or _flat(std) in forbidden:
            continue
        cmpd_by_smi.setdefault(std.canonical_smiles, std)
        bound_by_smi[std.canonical_smiles].append(c_bound)
        yr = _parse_year(rec.get("document_year"))
        if yr is not None:
            year_by_smi[std.canonical_smiles].append(yr)

    cmpds: list[StandardizedCompound] = []
    y_anc: list[float] = []
    y_tob: list[float] = []
    is_cens: list[bool] = []
    years: list[int | None] = []
    for smi in sorted(cmpd_by_smi.keys()):
        if smi in exact_by_smi:
            med = float(statistics.median(exact_by_smi[smi]))
            y_anc.append(med)
            y_tob.append(med)
            is_cens.append(False)
        elif smi in bound_by_smi:
            # Strictest (lowest) pIC50 upper bound when multiple right-censored assays exist
            y_anc.append(CENSORED_INACTIVE_PIC50)
            y_tob.append(float(min(bound_by_smi[smi])))
            is_cens.append(True)
        else:
            continue
        cmpds.append(cmpd_by_smi[smi])
        years.append(min(year_by_smi[smi]) if year_by_smi[smi] else None)

    return (
        cmpds,
        np.asarray(y_anc, dtype=np.float64),
        np.asarray(y_tob, dtype=np.float64),
        np.asarray(is_cens, dtype=bool),
        years,
    )


def _select_temporal_cutoff(
    years: list[int | None],
    *,
    y_cls: np.ndarray | None = None,
    min_test_frac: float = 0.15,
    max_test_frac: float = 0.35,
    min_class_per_split: int = 5,
) -> tuple[int | None, np.ndarray, np.ndarray]:
    """Select the largest cutoff_year giving 15-35% future test split with class balance."""
    valid_idx = np.array([i for i, yr in enumerate(years) if yr is not None], dtype=np.int32)
    if valid_idx.size < 20:
        return None, np.array([], dtype=np.int32), np.array([], dtype=np.int32)
    yr_arr = np.array([int(years[i]) for i in valid_idx], dtype=np.int32)
    unique_yrs = sorted(set(yr_arr.tolist()), reverse=True)

    best_yr: int | None = None
    best_dist = 999.0
    best_tr = np.array([], dtype=np.int32)
    best_te = np.array([], dtype=np.int32)

    for cut in unique_yrs[1:]:
        tr_mask = yr_arr <= cut
        te_mask = yr_arr > cut
        n_te = int(np.sum(te_mask))
        frac = n_te / valid_idx.size
        if frac < min_test_frac or frac > max_test_frac:
            continue
        tr = valid_idx[tr_mask]
        te = valid_idx[te_mask]
        if y_cls is not None:
            if (
                int(np.sum(y_cls[tr] == 1)) < min_class_per_split
                or int(np.sum(y_cls[tr] == 0)) < min_class_per_split
                or int(np.sum(y_cls[te] == 1)) < min_class_per_split
                or int(np.sum(y_cls[te] == 0)) < min_class_per_split
            ):
                continue
        dist = abs(frac - 0.20)
        if dist < best_dist:
            best_dist = dist
            best_yr = cut
            best_tr = tr
            best_te = te

    return best_yr, best_tr, best_te


def _eval_temporal_classifier(
    X: np.ndarray,
    y: np.ndarray,
    scaffolds: list[str],
    years: list[int | None],
    rf_margin: float,
    n_bootstrap: int = 1000,
) -> dict[str, Any]:
    n_missing = sum(1 for yr in years if yr is None)
    cut, tr_idx, te_idx = _select_temporal_cutoff(years, y_cls=y)
    if cut is None:
        return {"status": "insufficient_temporal_balance", "n_missing_year": n_missing}

    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_te, y_te = X[te_idx], y[te_idx]
    g_tr = [scaffolds[i] for i in tr_idx]
    scaf_tr_set = set(g_tr)
    novel_frac = float(np.mean([scaffolds[i] not in scaf_tr_set for i in te_idx]))

    # Inner scaffold CV on training period only to select model family and threshold
    inner = nested_scaffold_cv_evaluate(
        X_tr,
        y_tr,
        g_tr,
        outer_splits=3,
        inner_splits=2,
        rf_advantage_margin=rf_margin,
        n_jobs=-1,
        n_bootstrap=200,
    )
    sel_models = [s["selected_model"] for s in inner["outer_fold_selections"]]
    winner = max(set(sel_models), key=sel_models.count) if sel_models else "logistic_l2"
    thr = float(inner["mean_selected_threshold"])

    from sklearn.calibration import CalibratedClassifierCV

    min_c = min(int(np.sum(y_tr == 0)), int(np.sum(y_tr == 1)))
    base = build_candidate_pipelines()[winner]
    if winner == "random_forest":
        base.named_steps["clf"].set_params(n_jobs=-1)
    clf = CalibratedClassifierCV(estimator=base, method="sigmoid", cv=min(3, min_c)) if min_c >= 3 else clone(base)
    clf.fit(X_tr, y_tr)
    probs = clf.predict_proba(X_te)[:, 1]
    preds = (probs >= thr).astype(np.int32)

    roc_auc = float(roc_auc_score(y_te, probs))
    pr_auc = float(average_precision_score(y_te, probs))
    mcc = float(matthews_corrcoef(y_te, preds)) if len(np.unique(preds)) > 1 else 0.0
    sens = float(recall_score(y_te, preds, pos_label=1, zero_division=0))
    spec = float(recall_score(y_te, preds, pos_label=0, zero_division=0))
    brier = float(brier_score_loss(y_te, probs))
    ece = expected_calibration_error(y_te, probs)
    cis = bootstrap_binary_metrics_ci(
        y_te, probs, threshold=thr, preds=preds, n_bootstrap=n_bootstrap, seed=42, include_calibration=True
    )

    return {
        "status": "evaluated",
        "cutoff_year": int(cut),
        "n_missing_year": n_missing,
        "n_train": int(len(tr_idx)),
        "n_test": int(len(te_idx)),
        "n_test_pos": int(np.sum(y_te == 1)),
        "n_test_neg": int(np.sum(y_te == 0)),
        "novel_scaffold_fraction": round(novel_frac, 4),
        "selected_model": winner,
        "selected_threshold": round(thr, 3),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "mcc": round(mcc, 4),
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "brier_score": round(brier, 4),
        "ece": round(ece, 4),
        **cis,
    }


def _score_regression_predictions(
    y_anc: np.ndarray,
    y_tob: np.ndarray,
    is_cens: np.ndarray,
    y_pred: np.ndarray,
    *,
    n_bootstrap: int = 1000,
) -> dict[str, Any]:
    exact = ~is_cens
    out: dict[str, Any] = {}
    if int(np.sum(exact)) >= 5:
        ye = y_tob[exact]
        pe = y_pred[exact]
        rho_e = float(spearmanr(ye, pe).statistic)
        out["exact_n"] = int(np.sum(exact))
        out["exact_r2"] = round(float(r2_score(ye, pe)), 4)
        out["exact_rmse"] = round(float(root_mean_squared_error(ye, pe)), 4)
        out["exact_mae"] = round(float(mean_absolute_error(ye, pe)), 4)
        out["exact_spearman"] = round(0.0 if math.isnan(rho_e) else rho_e, 4)
        out["exact_ci95"] = bootstrap_regression_metrics_ci(ye, pe, n_bootstrap=n_bootstrap, seed=42)
    else:
        out["exact_n"] = int(np.sum(exact))
        out["exact_r2"] = None
        out["exact_rmse"] = None
        out["exact_mae"] = None
        out["exact_spearman"] = None
        out["exact_ci95"] = None

    rho_a = float(spearmanr(y_anc, y_pred).statistic)
    out["anchored_r2"] = round(float(r2_score(y_anc, y_pred)), 4)
    out["anchored_rmse"] = round(float(root_mean_squared_error(y_anc, y_pred)), 4)
    out["anchored_spearman"] = round(0.0 if math.isnan(rho_a) else rho_a, 4)
    out["harrell_c_index"] = round(harrell_censored_c_index(y_tob, y_pred, is_cens), 4)
    out["censoring_violations"] = censoring_violation_metrics(y_tob, y_pred, is_cens)
    return out


def _fit_tobit_inner_alpha(
    X_tr: np.ndarray,
    y_tob_tr: np.ndarray,
    is_cens_tr: np.ndarray,
    g_tr: np.ndarray,
) -> tuple[float, Pipeline]:
    unique_scaf = sorted(set(g_tr.tolist()))
    k_in = min(3, len(unique_scaf))
    if k_in < 2 or int(np.sum(~is_cens_tr)) < 10:
        pipe = _build_reg_pipe("tobit_l2", alpha=15.0)
        pipe.fit(X_tr, y_tob_tr, reg__is_censored=is_cens_tr)
        return 15.0, pipe

    best_alpha = 15.0
    best_nll = float("inf")
    gkf = GroupKFold(n_splits=k_in)
    for alpha in TOBIT_ALPHAS:
        nlls: list[float] = []
        for itr, iva in gkf.split(X_tr, y_tob_tr, groups=g_tr):
            pipe = _build_reg_pipe("tobit_l2", alpha=alpha)
            pipe.fit(X_tr[itr], y_tob_tr[itr], reg__is_censored=is_cens_tr[itr])
            X_va_t = pipe.named_steps["prep"].transform(X_tr[iva])
            nll = pipe.named_steps["reg"].tobit_nll(X_va_t, y_tob_tr[iva], is_cens_tr[iva])
            if np.isfinite(nll):
                nlls.append(nll)
        if nlls and float(np.mean(nlls)) < best_nll:
            best_nll = float(np.mean(nlls))
            best_alpha = alpha

    final_pipe = _build_reg_pipe("tobit_l2", alpha=best_alpha)
    final_pipe.fit(X_tr, y_tob_tr, reg__is_censored=is_cens_tr)
    return best_alpha, final_pipe


def _eval_pic50_scaffold_and_temporal(
    sym: str,
    cmpds: list[StandardizedCompound],
    y_anc: np.ndarray,
    y_tob: np.ndarray,
    is_cens: np.ndarray,
    years: list[int | None],
    n_bootstrap: int = 1000,
) -> dict[str, Any]:
    scaffolds = [murcko_scaffold_smiles(c) for c in cmpds]
    g_arr = np.asarray(scaffolds)
    X = np.vstack([featurize_compound(c) for c in cmpds]).astype(np.float32)

    k = min(5, len(set(scaffolds)))
    gkf = GroupKFold(n_splits=k)
    oof_preds: dict[str, np.ndarray] = {
        "ridge": np.zeros(len(y_anc), dtype=np.float64),
        "rf_regressor": np.zeros(len(y_anc), dtype=np.float64),
        "tobit_l2": np.zeros(len(y_anc), dtype=np.float64),
    }
    tobit_alphas_chosen: list[float] = []
    tobit_sigmas: list[float] = []

    for tr_idx, te_idx in gkf.split(X, y_anc, groups=g_arr):
        p_ridge = _build_reg_pipe("ridge", alpha=15.0)
        p_ridge.fit(X[tr_idx], y_anc[tr_idx])
        oof_preds["ridge"][te_idx] = p_ridge.predict(X[te_idx])

        p_rf = _build_reg_pipe("rf_regressor")
        p_rf.fit(X[tr_idx], y_anc[tr_idx])
        oof_preds["rf_regressor"][te_idx] = p_rf.predict(X[te_idx])

        a_opt, p_tob = _fit_tobit_inner_alpha(X[tr_idx], y_tob[tr_idx], is_cens[tr_idx], g_arr[tr_idx])
        oof_preds["tobit_l2"][te_idx] = p_tob.predict(X[te_idx])
        tobit_alphas_chosen.append(a_opt)
        tobit_sigmas.append(round(float(p_tob.named_steps["reg"].sigma_), 4))

    scaffold_out: dict[str, Any] = {}
    for name in ("ridge", "rf_regressor", "tobit_l2"):
        scaffold_out[name] = _score_regression_predictions(
            y_anc, y_tob, is_cens, oof_preds[name], n_bootstrap=n_bootstrap
        )
    scaffold_out["tobit_l2"]["selected_alphas"] = tobit_alphas_chosen
    scaffold_out["tobit_l2"]["mean_sigma"] = round(float(np.mean(tobit_sigmas)), 4)

    # Temporal split
    n_missing = sum(1 for yr in years if yr is None)
    cut, tr_idx, te_idx = _select_temporal_cutoff(years, y_cls=None)
    if cut is None or int(np.sum(~is_cens[te_idx])) < 5 or int(np.sum(~is_cens[tr_idx])) < 10:
        temporal_out: dict[str, Any] = {"status": "insufficient_temporal_balance", "n_missing_year": n_missing}
    else:
        scaf_tr_set = set(scaffolds[i] for i in tr_idx)
        novel_frac = float(np.mean([scaffolds[i] not in scaf_tr_set for i in te_idx]))
        t_models: dict[str, Any] = {}
        p_r = _build_reg_pipe("ridge", alpha=15.0)
        p_r.fit(X[tr_idx], y_anc[tr_idx])
        t_models["ridge"] = _score_regression_predictions(
            y_anc[te_idx], y_tob[te_idx], is_cens[te_idx], p_r.predict(X[te_idx]), n_bootstrap=n_bootstrap
        )
        p_rf = _build_reg_pipe("rf_regressor")
        p_rf.fit(X[tr_idx], y_anc[tr_idx])
        t_models["rf_regressor"] = _score_regression_predictions(
            y_anc[te_idx], y_tob[te_idx], is_cens[te_idx], p_rf.predict(X[te_idx]), n_bootstrap=n_bootstrap
        )
        a_opt, p_tob = _fit_tobit_inner_alpha(X[tr_idx], y_tob[tr_idx], is_cens[tr_idx], g_arr[tr_idx])
        t_models["tobit_l2"] = _score_regression_predictions(
            y_anc[te_idx], y_tob[te_idx], is_cens[te_idx], p_tob.predict(X[te_idx]), n_bootstrap=n_bootstrap
        )
        t_models["tobit_l2"]["selected_alpha"] = a_opt
        temporal_out = {
            "status": "evaluated",
            "cutoff_year": int(cut),
            "n_missing_year": n_missing,
            "n_train": int(len(tr_idx)),
            "n_test": int(len(te_idx)),
            "novel_scaffold_fraction": round(novel_frac, 4),
            "models": t_models,
        }

    return {
        "target": sym,
        "n_total": int(len(cmpds)),
        "n_exact": int(np.sum(~is_cens)),
        "n_censored": int(np.sum(is_cens)),
        "censored_fraction": round(float(np.mean(is_cens)), 4),
        "scaffold_cv": scaffold_out,
        "temporal_split": temporal_out,
    }


def export_calibration_grid_figure(
    cls_nested: dict[str, Any],
    out_svg: Path,
    out_png: Path,
) -> None:
    """Export a clean 6x6 reliability-curve grid covering all 33 calibrated QSAR classifiers."""
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    items = sorted(cls_nested.items(), key=lambda kv: kv[1]["ece"])
    n_cols, n_rows = 6, 6
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16.5, 16.0), dpi=160)
    axes_flat = axes.ravel()

    for idx, (sym, data) in enumerate(items):
        if idx >= len(axes_flat):
            break
        ax = axes_flat[idx]
        ax.plot([0, 1], [0, 1], "--", color="#94A3B8", lw=1.0, zorder=1)
        bins = [b for b in data["calibration_bins"] if b["count"] > 0]
        xs = [b["mean_predicted"] for b in bins]
        ys = [b["empirical_positive_rate"] for b in bins]
        sizes = [max(14.0, min(95.0, math.sqrt(b["count"]) * 7.0)) for b in bins]
        ax.plot(xs, ys, "-", color="#1E3A8A", lw=1.3, alpha=0.85, zorder=2)
        ax.scatter(xs, ys, s=sizes, color="#2563EB", edgecolor="white", linewidth=0.6, alpha=0.9, zorder=3)
        ax.set_title(f"{sym}", fontsize=9.2, fontweight="bold", pad=3)
        ax.text(
            0.04,
            0.91,
            f"ECE={data['ece']:.3f}\nBrier={data['brier_score']:.3f}",
            transform=ax.transAxes,
            fontsize=6.8,
            va="top",
            ha="left",
            color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CBD5E1", lw=0.5, alpha=0.9),
        )
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_yticks([0, 0.5, 1.0])
        ax.tick_params(labelsize=6.8)
        ax.grid(color="#E2E8F0", lw=0.5, alpha=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for idx in range(len(items), len(axes_flat)):
        ax = axes_flat[idx]
        ax.axis("off")
        if idx == len(items):
            ax.text(
                0.5,
                0.5,
                "Reliability Curves\n(Nested 5x3 Scaffold CV)\n\n"
                "x: Mean predicted prob.\n"
                "y: Empirical positive rate\n"
                "Dot size ∝ sqrt(bin n)\n"
                "Sorted best→worst ECE",
                ha="center",
                va="center",
                fontsize=8.2,
                color="#334155",
                bbox=dict(boxstyle="round,pad=0.5", fc="#F8FAFC", ec="#CBD5E1", lw=0.8),
            )

    fig.suptitle(
        "ADMETify Phase 2 — Per-Target Calibration Curves (33 ChEMBL Classifiers, Nested 5×3 Scaffold CV)",
        fontsize=13.0,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fig.savefig(out_svg, format="svg", bbox_inches="tight")
    fig.savefig(out_png, format="png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def export_validation_comparison_figure(
    report: dict[str, Any],
    out_svg: Path,
    out_png: Path,
) -> None:
    """Export 2-panel Phase 2 summary: (A) Nested Scaffold vs Temporal AUC; (B) Tobit vs Ridge/RF."""
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=180)

    # Panel A: Nested Scaffold CV vs Temporal Split ROC-AUC
    cls_nested = report["classifiers"]["nested_scaffold_cv"]
    cls_temp = report["classifiers"]["temporal_split"]
    both_syms = [s for s in sorted(cls_nested.keys()) if cls_temp.get(s, {}).get("status") == "evaluated"]
    if both_syms:
        nest_aucs = [cls_nested[s]["roc_auc"] for s in both_syms]
        temp_aucs = [cls_temp[s]["roc_auc"] for s in both_syms]
        x = np.arange(len(both_syms))
        w = 0.38
        ax_a.bar(x - w / 2, nest_aucs, width=w, color="#1E293B", label="Nested 5×3 Scaffold CV")
        ax_a.bar(x + w / 2, temp_aucs, width=w, color="#2563EB", alpha=0.88, label="Temporal Split (Future Docs)")
        ax_a.axhline(0.5, color="#94A3B8", ls="--", lw=1.0, label="Random (0.50)")
        ax_a.set_xticks(x)
        ax_a.set_xticklabels(both_syms, rotation=65, ha="right", fontsize=7.0)
        ax_a.set_ylim(0.10, 1.06)
        ax_a.set_ylabel("ROC-AUC")
        ax_a.set_title("A. Nested Scaffold CV vs. Chronological Temporal Split", fontsize=11, fontweight="bold", pad=22)
        ax_a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=3, fontsize=7.6, frameon=False)
        ax_a.grid(axis="y", color="#E2E8F0", lw=0.6)
        ax_a.spines["top"].set_visible(False)
        ax_a.spines["right"].set_visible(False)

    # Panel B: Censored-aware Harrell C-index (Tobit vs Anchored Ridge) on targets with >= 10% censoring
    reg_res = report["pic50_regressors"]["targets"]
    cens_items = [
        (sym, d)
        for sym, d in reg_res.items()
        if d.get("censored_fraction", 0.0) >= 0.10
    ]
    cens_items.sort(key=lambda kv: -kv[1]["censored_fraction"])
    top_cens = cens_items[:16]
    if top_cens:
        syms = [s for s, _ in top_cens]
        c_ridge = [d["scaffold_cv"]["ridge"]["harrell_c_index"] for _, d in top_cens]
        c_rf = [d["scaffold_cv"]["rf_regressor"]["harrell_c_index"] for _, d in top_cens]
        c_tobit = [d["scaffold_cv"]["tobit_l2"]["harrell_c_index"] for _, d in top_cens]
        x = np.arange(len(syms))
        w = 0.27
        ax_b.bar(x - w, c_ridge, width=w, color="#94A3B8", label="Anchored Ridge (4.3)")
        ax_b.bar(x, c_rf, width=w, color="#475569", label="Anchored RF (4.3)")
        ax_b.bar(x + w, c_tobit, width=w, color="#2563EB", label="Left-Censored Tobit L2")
        ax_b.set_xticks(x)
        ax_b.set_xticklabels(
            [f"{s}\n({int(d['censored_fraction']*100)}%)" for s, d in top_cens],
            rotation=55,
            ha="right",
            fontsize=6.9,
        )
        ax_b.set_ylim(0.55, 0.96)
        ax_b.set_ylabel("Harrell Left-Censored C-index")
        ax_b.set_title("B. Censored Ranking: Tobit L2 vs. Anchored Baselines (% Cens.)", fontsize=11, fontweight="bold", pad=22)
        ax_b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=3, fontsize=7.6, frameon=False)
        ax_b.grid(axis="y", color="#E2E8F0", lw=0.6)
        ax_b.spines["top"].set_visible(False)
        ax_b.spines["right"].set_visible(False)

    fig.suptitle(
        "ADMETify Phase 2 — Rigorous Generalization & Censored Regression Benchmark",
        fontsize=12.8,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_svg, format="svg", bbox_inches="tight")
    fig.savefig(out_png, format="png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ADMETify Phase 2 validation suite.")
    parser.add_argument("--qsar-cache", type=Path, default=DEFAULT_QSAR_CACHE_DIR)
    parser.add_argument("--pic50-cache", type=Path, default=DEFAULT_PIC50_CACHE_DIR)
    parser.add_argument("--bowes-cache", type=Path, default=DEFAULT_BOWES_CACHE_DIR)
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    args = parser.parse_args()

    t0 = time.time()
    forbidden = collect_forbidden_smiles()
    legacy_cls = json.loads(DEFAULT_QSAR_METRICS_PATH.read_text(encoding="utf-8"))["enzymes"]
    bowes_syms = {spec["symbol"] for spec in BOWES_TARGETS}
    subgraph = json.loads(DEFAULT_SUBGRAPH_PATH.read_text(encoding="utf-8"))["enzymes"]

    print(f"=== ADMETify Phase 2 Validation (forbidden={len(forbidden)}, bootstrap={args.n_bootstrap}) ===", flush=True)

    # --- Studies A & B (Classifiers) ---
    cls_nested: dict[str, Any] = {}
    cls_temporal: dict[str, Any] = {}
    cls_legacy_compare: dict[str, Any] = {}

    for enz in subgraph:
        sym = enz["symbol"]
        info = legacy_cls.get(sym, {})
        if info.get("status") != "trained":
            continue
        cutoff = float(info.get("active_pchembl_cutoff", 6.0))
        rf_margin = RF_ADVANTAGE_MARGIN if sym in bowes_syms else 0.0
        if sym in bowes_syms:
            cmpds, y, years = _load_bowes_cls_dataset(sym, args.pic50_cache, args.bowes_cache, forbidden, cutoff)
        else:
            cmpds, y, years = _load_core_cls_dataset(sym, args.qsar_cache, forbidden, cutoff)

        scaffolds = [murcko_scaffold_smiles(c) for c in cmpds]
        X = np.vstack([featurize_compound(c) for c in cmpds]).astype(np.float32)

        nest = nested_scaffold_cv_evaluate(
            X,
            y,
            scaffolds,
            outer_splits=5,
            inner_splits=3,
            rf_advantage_margin=rf_margin,
            n_jobs=-1,
            n_bootstrap=args.n_bootstrap,
        )
        temp = _eval_temporal_classifier(X, y, scaffolds, years, rf_margin=rf_margin, n_bootstrap=args.n_bootstrap)

        leg_win = info["winning_model"]
        leg_auc = float(info["candidates"][leg_win]["roc_auc"])
        leg_mcc = float(info["candidates"][leg_win]["mcc"])
        cls_nested[sym] = nest
        cls_temporal[sym] = temp
        cls_legacy_compare[sym] = {
            "legacy_oof_model": leg_win,
            "legacy_oof_roc_auc": leg_auc,
            "nested_outer_roc_auc": nest["roc_auc"],
            "roc_auc_optimism_delta": round(leg_auc - nest["roc_auc"], 4),
            "legacy_oof_mcc": leg_mcc,
            "nested_outer_mcc": nest["mcc"],
            "mcc_optimism_delta": round(leg_mcc - nest["mcc"], 4),
        }
        t_str = f"TempAUC={temp['roc_auc']:.3f}(n={temp['n_test']})" if temp["status"] == "evaluated" else "Temp=N/A"
        print(
            f"[CLS] {sym:9s} n={len(cmpds):4d} | NestAUC={nest['roc_auc']:.3f} {nest['roc_auc_ci95']} "
            f"(d={leg_auc - nest['roc_auc']:+.3f}) MCC={nest['mcc']:.3f} ECE={nest['ece']:.3f} | {t_str}",
            flush=True,
        )

    # --- Study C (pIC50 Tobit vs Anchored Ridge/RF + Temporal) ---
    pic50_targets: dict[str, Any] = {}
    for enz in subgraph:
        sym = enz["symbol"]
        if not (args.pic50_cache / f"{sym}_act_3k.json").exists():
            continue
        cmpds, y_anc, y_tob, is_cens, years = _load_pic50_censored_dataset(sym, args.pic50_cache, forbidden)
        if len(cmpds) < MIN_REGRESSION_SAMPLES:
            print(f"[REG] {sym:9s} SKIP (n={len(cmpds)})", flush=True)
            continue
        res = _eval_pic50_scaffold_and_temporal(
            sym, cmpds, y_anc, y_tob, is_cens, years, n_bootstrap=args.n_bootstrap
        )
        pic50_targets[sym] = res
        r_m = res["scaffold_cv"]["ridge"]
        rf_m = res["scaffold_cv"]["rf_regressor"]
        t_m = res["scaffold_cv"]["tobit_l2"]
        print(
            f"[REG] {sym:9s} n={res['n_total']:4d} (cens={res['n_censored']:3d},{res['censored_fraction']*100:4.1f}%) | "
            f"ExRMSE: R={r_m['exact_rmse']} RF={rf_m['exact_rmse']} T={t_m['exact_rmse']} | "
            f"C-idx: R={r_m['harrell_c_index']:.3f} RF={rf_m['harrell_c_index']:.3f} T={t_m['harrell_c_index']:.3f} | "
            f"Viol: R={r_m['censoring_violations']['violation_rate']:.2f} T={t_m['censoring_violations']['violation_rate']:.2f}",
            flush=True,
        )

    # Summaries
    nest_aucs = [d["roc_auc"] for d in cls_nested.values()]
    nest_mccs = [d["mcc"] for d in cls_nested.values()]
    nest_briers = [d["brier_score"] for d in cls_nested.values()]
    nest_eces = [d["ece"] for d in cls_nested.values()]
    opt_auc_deltas = [d["roc_auc_optimism_delta"] for d in cls_legacy_compare.values()]
    opt_mcc_deltas = [d["mcc_optimism_delta"] for d in cls_legacy_compare.values()]

    eval_temp_cls = [d for d in cls_temporal.values() if d.get("status") == "evaluated"]
    temp_aucs = [d["roc_auc"] for d in eval_temp_cls]
    temp_mccs = [d["mcc"] for d in eval_temp_cls]
    temp_novel_fracs = [d["novel_scaffold_fraction"] for d in eval_temp_cls]

    reg_list = list(pic50_targets.values())
    tobit_beats_ridge_cidx = sum(
        1 for d in reg_list if d["scaffold_cv"]["tobit_l2"]["harrell_c_index"] > d["scaffold_cv"]["ridge"]["harrell_c_index"]
    )
    tobit_beats_ridge_exrmse = sum(
        1
        for d in reg_list
        if d["scaffold_cv"]["tobit_l2"]["exact_rmse"] is not None
        and d["scaffold_cv"]["ridge"]["exact_rmse"] is not None
        and d["scaffold_cv"]["tobit_l2"]["exact_rmse"] < d["scaffold_cv"]["ridge"]["exact_rmse"]
    )
    tobit_beats_both_cidx = sum(
        1
        for d in reg_list
        if d["scaffold_cv"]["tobit_l2"]["harrell_c_index"] > max(
            d["scaffold_cv"]["ridge"]["harrell_c_index"],
            d["scaffold_cv"]["rf_regressor"]["harrell_c_index"],
        )
    )
    tobit_beats_both_exrmse = sum(
        1
        for d in reg_list
        if d["scaffold_cv"]["tobit_l2"]["exact_rmse"] is not None
        and d["scaffold_cv"]["tobit_l2"]["exact_rmse"] < min(
            d["scaffold_cv"]["ridge"]["exact_rmse"],
            d["scaffold_cv"]["rf_regressor"]["exact_rmse"],
        )
    )
    reg_temp_eval = [d for d in reg_list if d["temporal_split"].get("status") == "evaluated"]

    report: dict[str, Any] = {
        "protocol": {
            "nested_cv": "Outer 5-fold Bemis-Murcko scaffold GroupKFold, inner 3-fold scaffold GroupKFold (zero leakage)",
            "temporal_split": "Earliest document_year per canonical SMILES; largest cutoff yielding 15-35% future test",
            "tobit_model": "L2-regularized left-censored Tobit (Olsen 1978 convex reparameterization, inner alpha in {5, 15, 50})",
            "forbidden_smiles_count": len(forbidden),
            "n_bootstrap": args.n_bootstrap,
            "runtime_seconds": round(time.time() - t0, 2),
        },
        "summary": {
            "classifiers": {
                "n_targets": len(cls_nested),
                "mean_nested_roc_auc": round(float(np.mean(nest_aucs)), 4),
                "mean_nested_mcc": round(float(np.mean(nest_mccs)), 4),
                "mean_nested_brier": round(float(np.mean(nest_briers)), 4),
                "mean_nested_ece": round(float(np.mean(nest_eces)), 4),
                "mean_roc_auc_optimism_delta": round(float(np.mean(opt_auc_deltas)), 4),
                "mean_mcc_optimism_delta": round(float(np.mean(opt_mcc_deltas)), 4),
                "n_temporal_evaluated": len(eval_temp_cls),
                "mean_temporal_roc_auc": round(float(np.mean(temp_aucs)), 4) if temp_aucs else None,
                "mean_temporal_mcc": round(float(np.mean(temp_mccs)), 4) if temp_mccs else None,
                "mean_temporal_novel_scaffold_fraction": round(float(np.mean(temp_novel_fracs)), 4) if temp_novel_fracs else None,
            },
            "pic50_regressors": {
                "n_targets": len(reg_list),
                "mean_exact_rmse": {
                    k: round(float(np.mean([d["scaffold_cv"][k]["exact_rmse"] for d in reg_list if d["scaffold_cv"][k]["exact_rmse"] is not None])), 4)
                    for k in ("ridge", "rf_regressor", "tobit_l2")
                },
                "mean_exact_r2": {
                    k: round(float(np.mean([d["scaffold_cv"][k]["exact_r2"] for d in reg_list if d["scaffold_cv"][k]["exact_r2"] is not None])), 4)
                    for k in ("ridge", "rf_regressor", "tobit_l2")
                },
                "mean_exact_spearman": {
                    k: round(float(np.mean([d["scaffold_cv"][k]["exact_spearman"] for d in reg_list if d["scaffold_cv"][k]["exact_spearman"] is not None])), 4)
                    for k in ("ridge", "rf_regressor", "tobit_l2")
                },
                "mean_harrell_c_index": {
                    k: round(float(np.mean([d["scaffold_cv"][k]["harrell_c_index"] for d in reg_list])), 4)
                    for k in ("ridge", "rf_regressor", "tobit_l2")
                },
                "mean_censored_violation_rate": {
                    k: round(float(np.mean([d["scaffold_cv"][k]["censoring_violations"]["violation_rate"] for d in reg_list])), 4)
                    for k in ("ridge", "rf_regressor", "tobit_l2")
                },
                "tobit_beats_ridge_c_index_count": tobit_beats_ridge_cidx,
                "tobit_beats_ridge_exact_rmse_count": tobit_beats_ridge_exrmse,
                "tobit_beats_both_c_index_count": tobit_beats_both_cidx,
                "tobit_beats_both_exact_rmse_count": tobit_beats_both_exrmse,
                "n_temporal_evaluated": len(reg_temp_eval),
                "temporal_mean_harrell_c_index": {
                    k: round(float(np.mean([d["temporal_split"]["models"][k]["harrell_c_index"] for d in reg_temp_eval])), 4)
                    for k in ("ridge", "rf_regressor", "tobit_l2")
                }
                if reg_temp_eval
                else None,
                "temporal_mean_exact_rmse": {
                    k: round(float(np.mean([d["temporal_split"]["models"][k]["exact_rmse"] for d in reg_temp_eval if d["temporal_split"]["models"][k]["exact_rmse"] is not None])), 4)
                    for k in ("ridge", "rf_regressor", "tobit_l2")
                }
                if reg_temp_eval
                else None,
            },
        },
        "classifiers": {
            "nested_scaffold_cv": cls_nested,
            "temporal_split": cls_temporal,
            "legacy_vs_nested": cls_legacy_compare,
        },
        "pic50_regressors": {
            "targets": pic50_targets,
        },
    }

    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    export_calibration_grid_figure(
        cls_nested,
        out_svg=args.results_dir / "per_target_calibration_curves.svg",
        out_png=args.results_dir / "per_target_calibration_curves.png",
    )
    export_validation_comparison_figure(
        report,
        out_svg=args.results_dir / "phase2_validation_comparison.svg",
        out_png=args.results_dir / "phase2_validation_comparison.png",
    )

    print("\n=== Phase 2 Summary ===")
    print(json.dumps(report["summary"], indent=2))
    print(f"Saved report -> {args.report_out} (elapsed={report['protocol']['runtime_seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
