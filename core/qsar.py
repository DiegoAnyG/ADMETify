"""Lightweight scikit-learn QSAR inhibitor classifiers with Murcko scaffold CV & Platt calibration."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
from rdkit import DataStructs
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from core.chemistry import (
    DEFAULT_MORGAN_BITS,
    StandardizedCompound,
    tanimoto_similarity,
)

DEFAULT_QSAR_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "qsar_inhibitors.joblib"
DEFAULT_QSAR_METRICS_PATH = Path(__file__).resolve().parent.parent / "models" / "qsar_metrics.json"
DEFAULT_PIC50_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "qsar_pic50.joblib"
DEFAULT_PIC50_METRICS_PATH = Path(__file__).resolve().parent.parent / "models" / "qsar_pic50_metrics.json"
DEFAULT_QSAR_THRESHOLD = 0.50
DEFAULT_QSAR_AD_TANIMOTO = 0.20
DEFAULT_QSAR_HIGH_CONFIDENCE_TANIMOTO = 0.45
MIN_CLASS_SAMPLES = 15


def classify_ad_confidence(
    max_sim: float,
    in_descriptor_box: bool,
    ad_tanimoto: float = DEFAULT_QSAR_AD_TANIMOTO,
    high_confidence_tanimoto: float = DEFAULT_QSAR_HIGH_CONFIDENCE_TANIMOTO,
) -> str:
    """Classify OECD Principle 3 model applicability confidence into three tiers."""
    if not in_descriptor_box or max_sim < ad_tanimoto:
        return "out_of_domain"
    if max_sim >= high_confidence_tanimoto:
        return "high_confidence"
    return "borderline_extrapolation"


def ad_confidence_weight(
    max_sim: float,
    in_descriptor_box: bool,
    ad_tanimoto: float = DEFAULT_QSAR_AD_TANIMOTO,
    high_confidence_tanimoto: float = DEFAULT_QSAR_HIGH_CONFIDENCE_TANIMOTO,
) -> float:
    """Compute continuous OECD Principle 3 AD confidence weight in [0.0, 1.0].

    Out-of-domain queries receive 0.0, high-confidence queries (>= 0.45) receive
    1.0, and borderline extrapolation queries scale quadratically on [0.05, 1.0].
    """
    if not in_descriptor_box or max_sim < ad_tanimoto:
        return 0.0
    if max_sim >= high_confidence_tanimoto:
        return 1.0
    span = max(high_confidence_tanimoto - ad_tanimoto, 1e-6)
    frac = (max_sim - ad_tanimoto) / span
    return round(0.05 + 0.95 * (frac * frac), 4)

DESCRIPTOR_KEYS: tuple[str, ...] = (
    "mw",
    "logp",
    "tpsa",
    "hbd",
    "hba",
    "rotatable_bonds",
    "heavy_atoms",
    "qed",
    "fraction_csp3",
    "chiral_centers",
)
AD_DESCRIPTOR_KEYS: tuple[str, ...] = ("mw", "logp", "tpsa", "heavy_atoms")


def compute_descriptor_bounds(
    compounds: Sequence[StandardizedCompound],
) -> dict[str, tuple[float, float]]:
    """Compute min/max physicochemical descriptor bounds across training compounds."""
    bounds: dict[str, tuple[float, float]] = {}
    for key in AD_DESCRIPTOR_KEYS:
        vals = [float(c.descriptors[key]) for c in compounds]
        bounds[key] = (min(vals), max(vals))
    return bounds


def featurize_compound(compound: StandardizedCompound) -> np.ndarray:
    """Build a 2058-dim float32 feature vector (2048 chiral ECFP4 bits + 10 descriptors)."""
    fp_arr = np.zeros((DEFAULT_MORGAN_BITS,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(compound.fingerprint, fp_arr)
    desc_arr = np.array([float(compound.descriptors[k]) for k in DESCRIPTOR_KEYS], dtype=np.float32)
    return np.concatenate([fp_arr, desc_arr])


def murcko_scaffold_smiles(compound: StandardizedCompound) -> str:
    """Return Bemis-Murcko scaffold SMILES (falling back to canonical SMILES if acyclic)."""
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=compound.mol)
    return scaffold if scaffold else compound.canonical_smiles


def build_candidate_pipelines(include_phase3: bool = False) -> dict[str, Pipeline]:
    """Construct deterministic QSAR classifier pipelines (2 core, +2 Phase 3 families)."""
    n_fp = DEFAULT_MORGAN_BITS
    n_total = n_fp + len(DESCRIPTOR_KEYS)
    preprocessor = ColumnTransformer(
        transformers=[
            ("fp", "passthrough", slice(0, n_fp)),
            ("desc", StandardScaler(), slice(n_fp, n_total)),
        ]
    )
    pipelines: dict[str, Pipeline] = {
        "logistic_l2": Pipeline(
            [
                ("prep", clone(preprocessor)),
                (
                    "clf",
                    LogisticRegression(
                        C=0.5,
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("prep", clone(preprocessor)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=150,
                        max_depth=12,
                        min_samples_leaf=2,
                        class_weight="balanced_subsample",
                        random_state=42,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
    }
    if include_phase3:
        pipelines["grad_boost"] = Pipeline(
            [
                ("prep", clone(preprocessor)),
                (
                    "clf",
                    GradientBoostingClassifier(
                        n_estimators=100,
                        max_depth=3,
                        learning_rate=0.08,
                        subsample=0.8,
                        max_features="sqrt",
                        random_state=42,
                    ),
                ),
            ]
        )
        pipelines["mlp_relu"] = Pipeline(
            [
                ("prep", clone(preprocessor)),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(64,),
                        activation="relu",
                        alpha=1.0,
                        max_iter=150,
                        early_stopping=True,
                        n_iter_no_change=12,
                        random_state=42,
                    ),
                ),
            ]
        )
    return pipelines


def build_regressor_pipelines(include_phase3: bool = True) -> dict[str, Pipeline]:
    """Construct deterministic QSAR regressor pipelines (linear, RF, GBDT, MLP)."""
    n_fp = DEFAULT_MORGAN_BITS
    n_total = n_fp + len(DESCRIPTOR_KEYS)
    preprocessor = ColumnTransformer(
        transformers=[
            ("fp", "passthrough", slice(0, n_fp)),
            ("desc", StandardScaler(), slice(n_fp, n_total)),
        ]
    )
    pipelines: dict[str, Pipeline] = {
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
    if include_phase3:
        pipelines["grad_boost_reg"] = Pipeline(
            [
                ("prep", clone(preprocessor)),
                (
                    "reg",
                    GradientBoostingRegressor(
                        n_estimators=100,
                        max_depth=3,
                        learning_rate=0.08,
                        subsample=0.8,
                        max_features="sqrt",
                        random_state=42,
                    ),
                ),
            ]
        )
        pipelines["mlp_reg"] = Pipeline(
            [
                ("prep", clone(preprocessor)),
                (
                    "reg",
                    MLPRegressor(
                        hidden_layer_sizes=(64,),
                        activation="relu",
                        alpha=2.0,
                        max_iter=200,
                        early_stopping=True,
                        n_iter_no_change=12,
                        random_state=42,
                    ),
                ),
            ]
        )
    return pipelines


def build_calibrated_pipeline(model_name: str, cv_folds: int = 3) -> CalibratedClassifierCV:
    """Wrap a candidate pipeline in Platt sigmoid probability calibration."""
    base_pipe = build_candidate_pipelines(include_phase3=True)[model_name]
    return CalibratedClassifierCV(estimator=base_pipe, method="sigmoid", cv=cv_folds)


def compute_classifier_uncertainty(
    fold_probs: Sequence[float],
    ad_tier: str,
    target_ece: float = 0.10,
) -> dict[str, Any]:
    """Compute calibrated per-prediction uncertainty interval from Platt fold dispersion & ECE."""
    arr = np.asarray(fold_probs, dtype=np.float64)
    p_mean = float(np.mean(arr)) if arr.size else 0.5
    p_std = float(np.std(arr, ddof=0)) if arr.size > 1 else 0.0
    scale = 1.0 if ad_tier == "high_confidence" else (1.35 if ad_tier == "borderline_extrapolation" else 1.80)
    half_w = math.sqrt((1.645 * p_std) ** 2 + (0.5 * max(0.0, float(target_ece))) ** 2) * scale
    lo = max(0.0, p_mean - half_w)
    hi = min(1.0, p_mean + half_w)
    if half_w <= 0.12 and ad_tier == "high_confidence":
        tier = "low"
    elif half_w <= 0.22 and ad_tier != "out_of_domain":
        tier = "moderate"
    else:
        tier = "high"
    return {
        "prob_std": round(p_std, 4),
        "prob_interval_90": [round(lo, 4), round(hi, 4)],
        "uncertainty_tier": tier,
    }


def compute_regression_interval(
    pred: float,
    residual_q90: float,
    ad_tier: str = "high_confidence",
) -> dict[str, Any]:
    """Compute AD-scaled 90% prediction interval around a regression point estimate."""
    scale = 1.0 if ad_tier == "high_confidence" else (1.35 if ad_tier == "borderline_extrapolation" else 1.80)
    half_w = max(0.0, float(residual_q90)) * scale
    return {
        "interval_90": [round(float(pred) - half_w, 4), round(float(pred) + half_w, 4)],
        "half_width_90": round(half_w, 4),
    }


def select_optimal_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    min_threshold: float = 0.20,
    max_threshold: float = 0.70,
) -> float:
    """Select the decision threshold in [min_threshold, max_threshold] maximizing MCC."""
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return DEFAULT_QSAR_THRESHOLD

    best_threshold = DEFAULT_QSAR_THRESHOLD
    best_mcc = -2.0
    for cand in np.linspace(min_threshold, max_threshold, 51):
        preds = (probs >= cand).astype(int)
        if len(np.unique(preds)) < 2:
            continue
        mcc = float(matthews_corrcoef(y_true, preds))
        if mcc > best_mcc + 1e-9 or (
            abs(mcc - best_mcc) <= 1e-9 and abs(float(cand) - 0.50) < abs(best_threshold - 0.50)
        ):
            best_mcc = mcc
            best_threshold = float(cand)
    return round(best_threshold, 3)


def expected_calibration_error(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute weighted Expected Calibration Error (ECE) across uniform probability bins."""
    if len(y_true) == 0:
        return 0.0
    y_arr = np.asarray(y_true, dtype=np.float64)
    p_arr = np.asarray(probs, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_total = len(y_arr)
    for idx in range(n_bins):
        lo, hi = edges[idx], edges[idx + 1]
        if idx == n_bins - 1:
            mask = (p_arr >= lo) & (p_arr <= hi)
        else:
            mask = (p_arr >= lo) & (p_arr < hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        acc = float(np.mean(y_arr[mask]))
        conf = float(np.mean(p_arr[mask]))
        ece += (count / n_total) * abs(acc - conf)
    return round(float(ece), 4)


def bootstrap_roc_auc_ci(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> list[float]:
    """Compute a deterministic stratified 95% bootstrap confidence interval for ROC-AUC."""
    y_arr = np.asarray(y_true, dtype=np.int32)
    p_arr = np.asarray(probs, dtype=np.float64)
    pos_idx = np.where(y_arr == 1)[0]
    neg_idx = np.where(y_arr == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return [0.5, 0.5]

    rng = np.random.default_rng(seed)
    aucs: list[float] = []
    for _ in range(n_bootstrap):
        b_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        b_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        b_idx = np.concatenate([b_pos, b_neg])
        aucs.append(float(roc_auc_score(y_arr[b_idx], p_arr[b_idx])))

    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def compute_calibration_curve(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> list[dict[str, Any]]:
    """Compute uniform-bin reliability diagram statistics across [0, 1]."""
    y_arr = np.asarray(y_true, dtype=np.float64)
    p_arr = np.asarray(probs, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, Any]] = []
    for idx in range(n_bins):
        lo, hi = float(edges[idx]), float(edges[idx + 1])
        if idx == n_bins - 1:
            mask = (p_arr >= lo) & (p_arr <= hi)
        else:
            mask = (p_arr >= lo) & (p_arr < hi)
        count = int(np.sum(mask))
        bins.append(
            {
                "bin_lower": round(lo, 4),
                "bin_upper": round(hi, 4),
                "count": count,
                "mean_predicted": round(float(np.mean(p_arr[mask])), 4) if count else None,
                "empirical_positive_rate": round(float(np.mean(y_arr[mask])), 4) if count else None,
            }
        )
    return bins


def bootstrap_binary_metrics_ci(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    *,
    preds: np.ndarray | None = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
    include_calibration: bool = True,
) -> dict[str, list[float]]:
    """Compute deterministic stratified 95% bootstrap CIs for binary classification metrics."""
    y_arr = np.asarray(y_true, dtype=np.int32)
    p_arr = np.asarray(probs, dtype=np.float64)
    pos_idx = np.where(y_arr == 1)[0]
    neg_idx = np.where(y_arr == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        out: dict[str, list[float]] = {
            "roc_auc_ci95": [0.5, 0.5],
            "pr_auc_ci95": [0.0, 0.0],
            "mcc_ci95": [0.0, 0.0],
            "sensitivity_ci95": [0.0, 0.0],
            "specificity_ci95": [0.0, 0.0],
        }
        if include_calibration:
            out["brier_score_ci95"] = [0.0, 0.0]
            out["ece_ci95"] = [0.0, 0.0]
        return out

    rng = np.random.default_rng(seed)
    preds_arr = (
        np.asarray(preds, dtype=np.int32)
        if preds is not None
        else (p_arr >= float(threshold)).astype(np.int32)
    )
    rocs: list[float] = []
    prs: list[float] = []
    mccs: list[float] = []
    senss: list[float] = []
    specs: list[float] = []
    briers: list[float] = []
    eces: list[float] = []

    for _ in range(n_bootstrap):
        b_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        b_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        b_idx = np.concatenate([b_pos, b_neg])
        yb = y_arr[b_idx]
        pb = p_arr[b_idx]
        prb = preds_arr[b_idx]
        rocs.append(float(roc_auc_score(yb, pb)))
        prs.append(float(average_precision_score(yb, pb)))
        mccs.append(float(matthews_corrcoef(yb, prb)) if len(np.unique(prb)) > 1 else 0.0)
        senss.append(float(np.mean(prb[: len(b_pos)] == 1)))
        specs.append(float(np.mean(prb[len(b_pos) :] == 0)))
        if include_calibration:
            briers.append(float(np.mean((pb - yb) ** 2)))
            eces.append(expected_calibration_error(yb, pb))

    def _ci(vals: list[float]) -> list[float]:
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    result: dict[str, list[float]] = {
        "roc_auc_ci95": _ci(rocs),
        "pr_auc_ci95": _ci(prs),
        "mcc_ci95": _ci(mccs),
        "sensitivity_ci95": _ci(senss),
        "specificity_ci95": _ci(specs),
    }
    if include_calibration:
        result["brier_score_ci95"] = _ci(briers)
        result["ece_ci95"] = _ci(eces)
    return result


def bootstrap_regression_metrics_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, list[float]]:
    """Compute deterministic 95% bootstrap CIs for R2, RMSE, MAE, and Spearman rho."""
    from scipy.stats import spearmanr
    from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

    y_arr = np.asarray(y_true, dtype=np.float64)
    p_arr = np.asarray(y_pred, dtype=np.float64)
    n = len(y_arr)
    if n < 3:
        return {
            "r2_ci95": [0.0, 0.0],
            "rmse_ci95": [0.0, 0.0],
            "mae_ci95": [0.0, 0.0],
            "spearman_ci95": [0.0, 0.0],
        }

    rng = np.random.default_rng(seed)
    r2s: list[float] = []
    rmses: list[float] = []
    maes: list[float] = []
    rhos: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        yb = y_arr[idx]
        pb = p_arr[idx]
        if np.std(yb) < 1e-12:
            continue
        r2s.append(float(r2_score(yb, pb)))
        rmses.append(float(root_mean_squared_error(yb, pb)))
        maes.append(float(mean_absolute_error(yb, pb)))
        rho = float(spearmanr(yb, pb).statistic)
        rhos.append(0.0 if np.isnan(rho) else rho)

    def _ci(vals: list[float]) -> list[float]:
        if not vals:
            return [0.0, 0.0]
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    return {
        "r2_ci95": _ci(r2s),
        "rmse_ci95": _ci(rmses),
        "mae_ci95": _ci(maes),
        "spearman_ci95": _ci(rhos),
    }


def _build_nested_calibrated_pipeline(model_name: str, cv_folds: int = 3, n_jobs: int = 1) -> CalibratedClassifierCV:
    base_pipe = build_candidate_pipelines(include_phase3=True)[model_name]
    if model_name == "random_forest" and n_jobs != 1:
        base_pipe.named_steps["clf"].set_params(n_jobs=n_jobs)
    return CalibratedClassifierCV(estimator=base_pipe, method="sigmoid", cv=cv_folds)


def nested_scaffold_cv_evaluate(
    X: np.ndarray,
    y: np.ndarray,
    scaffolds: Sequence[str],
    *,
    outer_splits: int = 5,
    inner_splits: int = 3,
    candidate_names: Sequence[str] = ("logistic_l2", "random_forest"),
    rf_advantage_margin: float = 0.0,
    complex_model_margin: float = 0.0,
    n_jobs: int = 1,
    n_bootstrap: int = 1000,
    threshold: float = DEFAULT_QSAR_THRESHOLD,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full nested Bemis-Murcko scaffold CV with inner model-family & threshold selection.

    Outer folds are strictly untouched during model selection, Platt calibration, and
    threshold optimization. Both outer and inner loops use scaffold ``GroupKFold``.
    """
    unique_scaffolds = sorted(set(scaffolds))
    k_outer = min(outer_splits, len(unique_scaffolds))
    if k_outer < 2:
        raise ValueError("At least 2 unique scaffolds are required for nested scaffold CV.")

    groups = np.asarray(scaffolds)
    outer_gkf = GroupKFold(n_splits=k_outer)
    cand_tuple = tuple(candidate_names)
    eff_margin = float(max(rf_advantage_margin, complex_model_margin))

    oof_probs = np.full((len(y),), np.nan, dtype=np.float64)
    oof_preds = np.full((len(y),), -1, dtype=np.int32)
    oof_preds_fixed = np.full((len(y),), -1, dtype=np.int32)
    outer_fold_selections: list[dict[str, Any]] = []
    all_cands_pool = build_candidate_pipelines(include_phase3=True)

    for fold_idx, (tr_idx, te_idx) in enumerate(outer_gkf.split(X, y, groups=groups)):
        X_tr, y_tr, g_tr = X[tr_idx], y[tr_idx], groups[tr_idx]
        X_te = X[te_idx]
        min_class = min(int(np.sum(y_tr == 0)), int(np.sum(y_tr == 1)))
        if min_class < 1:
            continue

        # Inner scaffold GroupKFold for joint model-family + MCC-threshold selection
        unique_tr_scaf = sorted(set(g_tr.tolist()))
        k_inner = min(inner_splits, len(unique_tr_scaf))
        inner_scores: dict[str, dict[str, Any]] = {}

        if k_inner >= 2 and min_class >= 4:
            inner_gkf = GroupKFold(n_splits=k_inner)
            for model_name in cand_tuple:
                inner_oof = np.full((len(y_tr),), np.nan, dtype=np.float64)
                for itr, iva in inner_gkf.split(X_tr, y_tr, groups=g_tr):
                    y_itr = y_tr[itr]
                    imin = min(int(np.sum(y_itr == 0)), int(np.sum(y_itr == 1)))
                    if imin < 1:
                        continue
                    clf_in = (
                        _build_nested_calibrated_pipeline(model_name, cv_folds=min(3, imin), n_jobs=n_jobs)
                        if imin >= 3
                        else clone(all_cands_pool[model_name])
                    )
                    clf_in.fit(X_tr[itr], y_itr)
                    inner_oof[iva] = clf_in.predict_proba(X_tr[iva])[:, 1]
                valid_in = ~np.isnan(inner_oof)
                if np.any(valid_in) and len(np.unique(y_tr[valid_in])) >= 2:
                    in_auc = float(roc_auc_score(y_tr[valid_in], inner_oof[valid_in]))
                    in_brier = float(brier_score_loss(y_tr[valid_in], inner_oof[valid_in]))
                    in_thr = select_optimal_threshold(y_tr[valid_in], inner_oof[valid_in])
                else:
                    in_auc, in_brier, in_thr = 0.5, 0.25, threshold
                inner_scores[model_name] = {
                    "inner_roc_auc": round(in_auc, 4),
                    "inner_brier": round(in_brier, 4),
                    "inner_threshold": round(float(in_thr), 3),
                }

            # Baseline-first selection: non-linear families must beat logistic_l2 by eff_margin if present.
            if "logistic_l2" in inner_scores and eff_margin > 0.0:
                base_auc = inner_scores["logistic_l2"]["inner_roc_auc"]
                best_other = max(
                    (m for m in cand_tuple if m != "logistic_l2"),
                    key=lambda m: (inner_scores[m]["inner_roc_auc"], -inner_scores[m]["inner_brier"], m),
                    default="logistic_l2",
                )
                if (
                    best_other != "logistic_l2"
                    and inner_scores[best_other]["inner_roc_auc"] >= base_auc + eff_margin
                ):
                    selected_model = best_other
                else:
                    selected_model = "logistic_l2"
            else:
                selected_model = max(
                    cand_tuple,
                    key=lambda m: (inner_scores[m]["inner_roc_auc"], -inner_scores[m]["inner_brier"], m),
                )
            selected_thr = float(inner_scores[selected_model]["inner_threshold"])
        else:
            selected_model = cand_tuple[0]
            selected_thr = float(threshold)

        outer_clf = (
            _build_nested_calibrated_pipeline(selected_model, cv_folds=min(3, min_class), n_jobs=n_jobs)
            if min_class >= 3
            else clone(all_cands_pool[selected_model])
        )
        outer_clf.fit(X_tr, y_tr)
        val_probs = outer_clf.predict_proba(X_te)[:, 1]
        oof_probs[te_idx] = val_probs
        oof_preds[te_idx] = (val_probs >= selected_thr).astype(np.int32)
        oof_preds_fixed[te_idx] = (val_probs >= threshold).astype(np.int32)
        outer_fold_selections.append(
            {
                "outer_fold": fold_idx,
                "n_train": int(len(tr_idx)),
                "n_test": int(len(te_idx)),
                "selected_model": selected_model,
                "selected_threshold": round(selected_thr, 3),
                "inner_scores": inner_scores,
            }
        )

    valid_mask = ~np.isnan(oof_probs)
    y_eval = y[valid_mask]
    p_eval = oof_probs[valid_mask]
    pred_eval = oof_preds[valid_mask]
    pred_fixed = oof_preds_fixed[valid_mask]

    if len(np.unique(y_eval)) < 2:
        roc_auc = 0.5
        pr_auc = float(np.mean(y_eval)) if len(y_eval) else 0.0
    else:
        roc_auc = float(roc_auc_score(y_eval, p_eval))
        pr_auc = float(average_precision_score(y_eval, p_eval))

    mcc = float(matthews_corrcoef(y_eval, pred_eval)) if len(np.unique(pred_eval)) > 1 and len(np.unique(y_eval)) > 1 else 0.0
    fixed_mcc = float(matthews_corrcoef(y_eval, pred_fixed)) if len(np.unique(pred_fixed)) > 1 and len(np.unique(y_eval)) > 1 else 0.0
    sens = float(recall_score(y_eval, pred_eval, pos_label=1, zero_division=0))
    spec = float(recall_score(y_eval, pred_eval, pos_label=0, zero_division=0))
    f1 = float(f1_score(y_eval, pred_eval, zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_eval, pred_eval)) if len(np.unique(y_eval)) > 1 else 0.5
    brier = float(brier_score_loss(y_eval, p_eval))
    ece = expected_calibration_error(y_eval, p_eval)
    mean_thr = float(np.mean([s["selected_threshold"] for s in outer_fold_selections])) if outer_fold_selections else threshold
    cis = bootstrap_binary_metrics_ci(
        y_eval,
        p_eval,
        threshold=mean_thr,
        preds=pred_eval,
        n_bootstrap=n_bootstrap,
        seed=seed,
        include_calibration=True,
    )

    return {
        "n_oof_evaluated": int(np.sum(valid_mask)),
        "outer_splits": int(k_outer),
        "inner_splits": int(inner_splits),
        "rf_advantage_margin": float(rf_advantage_margin),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "mcc": round(mcc, 4),
        "fixed_050_mcc": round(fixed_mcc, 4),
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "f1": round(f1, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "brier_score": round(brier, 4),
        "ece": round(ece, 4),
        "mean_selected_threshold": round(mean_thr, 3),
        **cis,
        "calibration_bins": compute_calibration_curve(y_eval, p_eval, n_bins=10),
        "outer_fold_selections": outer_fold_selections,
    }


def scaffold_group_cv_evaluate(
    X: np.ndarray,
    y: np.ndarray,
    scaffolds: Sequence[str],
    n_splits: int = 5,
    threshold: float = DEFAULT_QSAR_THRESHOLD,
) -> dict[str, dict[str, Any]]:
    """Evaluate Platt-calibrated classifiers with nested threshold tuning and zero scaffold overlap."""
    unique_scaffolds = sorted(set(scaffolds))
    splits = min(n_splits, len(unique_scaffolds))
    if splits < 2:
        raise ValueError("At least 2 unique scaffolds are required for scaffold GroupKFold CV.")

    gkf = GroupKFold(n_splits=splits)
    groups = np.asarray(scaffolds)
    candidates = build_candidate_pipelines()
    results: dict[str, dict[str, Any]] = {}

    for model_name, base_pipeline in candidates.items():
        oof_probs = np.full((len(y),), np.nan, dtype=np.float64)
        oof_preds_nested = np.full((len(y),), -1, dtype=np.int32)
        oof_preds_fixed = np.full((len(y),), -1, dtype=np.int32)

        for train_idx, val_idx in gkf.split(X, y, groups=groups):
            y_train = y[train_idx]
            n_neg = int(np.sum(y_train == 0))
            n_pos = int(np.sum(y_train == 1))
            min_class = min(n_neg, n_pos)
            if min_class < 1:
                continue

            fold_threshold = threshold
            if min_class >= 4:
                inner_probs = np.full((len(train_idx),), np.nan, dtype=np.float64)
                skf = StratifiedKFold(n_splits=min(3, min_class), shuffle=True, random_state=42)
                for inner_tr, inner_va in skf.split(X[train_idx], y_train):
                    y_inner = y_train[inner_tr]
                    inner_min = min(int(np.sum(y_inner == 0)), int(np.sum(y_inner == 1)))
                    if inner_min < 1:
                        continue
                    inner_clf = (
                        build_calibrated_pipeline(model_name, cv_folds=min(3, inner_min))
                        if inner_min >= 3
                        else clone(base_pipeline)
                    )
                    inner_clf.fit(X[train_idx][inner_tr], y_inner)
                    inner_probs[inner_va] = inner_clf.predict_proba(X[train_idx][inner_va])[:, 1]
                valid_inner = ~np.isnan(inner_probs)
                if np.any(valid_inner):
                    fold_threshold = select_optimal_threshold(
                        y_train[valid_inner], inner_probs[valid_inner]
                    )
                clf = build_calibrated_pipeline(model_name, cv_folds=min(3, min_class))
            else:
                clf = clone(base_pipeline)

            clf.fit(X[train_idx], y_train)
            val_probs = clf.predict_proba(X[val_idx])[:, 1]
            oof_probs[val_idx] = val_probs
            oof_preds_nested[val_idx] = (val_probs >= fold_threshold).astype(np.int32)
            oof_preds_fixed[val_idx] = (val_probs >= threshold).astype(np.int32)

        valid_mask = ~np.isnan(oof_probs)
        y_eval = y[valid_mask]
        probs_eval = oof_probs[valid_mask]
        preds_nested = oof_preds_nested[valid_mask]
        preds_fixed = oof_preds_fixed[valid_mask]

        if len(np.unique(y_eval)) < 2:
            roc_auc = 0.5
            roc_auc_ci95 = [0.5, 0.5]
            pr_auc = float(np.mean(y_eval)) if len(y_eval) else 0.0
        else:
            roc_auc = float(roc_auc_score(y_eval, probs_eval))
            roc_auc_ci95 = bootstrap_roc_auc_ci(y_eval, probs_eval)
            pr_auc = float(average_precision_score(y_eval, probs_eval))

        optimal_threshold = select_optimal_threshold(y_eval, probs_eval)
        sensitivity = float(recall_score(y_eval, preds_nested, pos_label=1, zero_division=0))
        specificity = float(recall_score(y_eval, preds_nested, pos_label=0, zero_division=0))
        f1 = float(f1_score(y_eval, preds_nested, zero_division=0))
        mcc = float(matthews_corrcoef(y_eval, preds_nested)) if len(np.unique(y_eval)) >= 2 else 0.0
        bal_acc = float(balanced_accuracy_score(y_eval, preds_nested)) if len(np.unique(y_eval)) >= 2 else 0.5

        fixed_sens = float(recall_score(y_eval, preds_fixed, pos_label=1, zero_division=0))
        fixed_spec = float(recall_score(y_eval, preds_fixed, pos_label=0, zero_division=0))
        fixed_mcc = float(matthews_corrcoef(y_eval, preds_fixed)) if len(np.unique(y_eval)) >= 2 else 0.0

        brier = float(brier_score_loss(y_eval, probs_eval))
        ece = expected_calibration_error(y_eval, probs_eval)

        results[model_name] = {
            "roc_auc": round(roc_auc, 4),
            "roc_auc_ci95": roc_auc_ci95,
            "pr_auc": round(pr_auc, 4),
            "brier_score": round(brier, 4),
            "ece": round(ece, 4),
            "optimal_threshold": round(optimal_threshold, 3),
            "sensitivity": round(sensitivity, 4),
            "specificity": round(specificity, 4),
            "f1": round(f1, 4),
            "mcc": round(mcc, 4),
            "balanced_accuracy": round(bal_acc, 4),
            "fixed_050_sensitivity": round(fixed_sens, 4),
            "fixed_050_specificity": round(fixed_spec, 4),
            "fixed_050_mcc": round(fixed_mcc, 4),
            "n_oof_evaluated": int(np.sum(valid_mask)),
        }

    return results


@dataclass
class QsarModelRegistry:
    """Container for per-enzyme trained QSAR inhibitor classifiers and train-domain FPs."""

    models: dict[str, dict[str, Any]]
    metadata: dict[str, Any]
    _decoded_fps_cache: dict[str, list[Any]] = field(default_factory=dict, init=False, repr=False)

    def has_model(self, enzyme_symbol: str) -> bool:
        """Return True if a trained QSAR inhibitor classifier is available for enzyme_symbol."""
        return enzyme_symbol in self.models

    def _get_decoded_train_fps(self, enzyme_symbol: str) -> list[Any]:
        cached = self._decoded_fps_cache.get(enzyme_symbol)
        if cached is not None:
            return cached
        entry = self.models[enzyme_symbol]
        decoded = [DataStructs.ExplicitBitVect(fp_bytes) for fp_bytes in entry.get("train_fps_bin", [])]
        self._decoded_fps_cache[enzyme_symbol] = decoded
        return decoded

    def predict_inhibitor_prob(
        self,
        enzyme_symbol: str,
        compound: StandardizedCompound,
        ad_tanimoto: float = DEFAULT_QSAR_AD_TANIMOTO,
    ) -> dict[str, Any] | None:
        """Predict calibrated inhibition probability and check model-level Tanimoto AD."""
        entry = self.models.get(enzyme_symbol)
        if entry is None:
            return None

        X_query = featurize_compound(compound).reshape(1, -1)
        pipe = entry["pipeline"]
        cal_clfs = getattr(pipe, "calibrated_classifiers_", None)
        if cal_clfs:
            fold_probs = [float(cc.predict_proba(X_query)[0, 1]) for cc in cal_clfs]
            prob = float(np.mean(fold_probs))
        else:
            prob = float(pipe.predict_proba(X_query)[0, 1])
            fold_probs = [prob]

        train_fps = self._get_decoded_train_fps(enzyme_symbol)
        if train_fps:
            sims = DataStructs.BulkTanimotoSimilarity(compound.fingerprint, train_fps)
            max_sim = float(max(sims))
        else:
            max_sim = 0.0

        descriptor_bounds: dict[str, tuple[float, float]] = entry.get("descriptor_bounds", {})
        in_descriptor_box = all(
            lo <= float(compound.descriptors[k]) <= hi
            for k, (lo, hi) in descriptor_bounds.items()
        )

        cv_metrics = entry.get("scaffold_cv_metrics", {})
        target_ece = float(cv_metrics.get("ece", 0.10))
        ad_tier = classify_ad_confidence(max_sim, in_descriptor_box, ad_tanimoto=ad_tanimoto)
        ad_weight = ad_confidence_weight(max_sim, in_descriptor_box, ad_tanimoto=ad_tanimoto)
        unc = compute_classifier_uncertainty(fold_probs, ad_tier, target_ece=target_ece)
        return {
            "probability": round(prob, 4),
            "threshold": round(float(entry.get("threshold", DEFAULT_QSAR_THRESHOLD)), 4),
            "model_type": entry["model_type"],
            "scaffold_cv_roc_auc": float(cv_metrics.get("roc_auc", 0.0)),
            "scaffold_cv_ece": round(target_ece, 4),
            "max_train_tanimoto": round(max_sim, 4),
            "in_descriptor_box": in_descriptor_box,
            "in_model_domain": (max_sim >= ad_tanimoto) and in_descriptor_box,
            "ad_confidence_tier": ad_tier,
            "ad_confidence_weight": ad_weight,
            **unc,
        }

    def save(self, path: Path | str | None = None) -> Path:
        """Persist model bundle to disk using joblib compression."""
        target = Path(path) if path is not None else DEFAULT_QSAR_MODEL_PATH
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"models": self.models, "metadata": self.metadata}, target, compress=3)
        return target

    @classmethod
    def load(cls, path: Path | str | None = None) -> QsarModelRegistry | None:
        """Load a persisted QSAR model bundle (cached by path and mtime) if present."""
        target = Path(path) if path is not None else DEFAULT_QSAR_MODEL_PATH
        if not target.exists():
            return None
        resolved = target.resolve()
        return _load_registry_cached(str(resolved), resolved.stat().st_mtime_ns)


@lru_cache(maxsize=4)
def _load_registry_cached(resolved_path: str, _mtime_ns: int) -> QsarModelRegistry:
    payload = joblib.load(resolved_path)
    return QsarModelRegistry(models=payload["models"], metadata=payload.get("metadata", {}))


def compute_fractional_occupancy(
    conc_unbound_uM: float,
    ic50_uM: float,
    enzyme_symbol: str,
    *,
    herg_margin_multiplier: float = 30.0,
) -> float:
    """Compute Hill-Langmuir fractional target occupancy theta = C_eff / (C_eff + IC50).

    Applies the ICH S7B / Redfern 30x safety margin for cardiac hERG channels.
    """
    effective_c = herg_margin_multiplier * float(conc_unbound_uM) if enzyme_symbol == "hERG" else float(conc_unbound_uM)
    if effective_c <= 0.0:
        return 0.0
    return float(effective_c / (effective_c + max(float(ic50_uM), 1e-6)))


@dataclass
class QsarPic50Registry:
    """Container for per-enzyme ChEMBL pIC50 QSAR regressors (IC50_uM = 10^(6 - pIC50))."""

    models: dict[str, dict[str, Any]]
    metadata: dict[str, Any]

    def has_model(self, enzyme_symbol: str) -> bool:
        """Return True if a trained pIC50 regressor exists for enzyme_symbol."""
        return enzyme_symbol in self.models

    def predict_pic50(
        self,
        enzyme_symbol: str,
        compound: StandardizedCompound,
    ) -> dict[str, Any] | None:
        """Predict quantitative pIC50 and estimated IC50 (uM) from molecular structure."""
        entry = self.models.get(enzyme_symbol)
        if entry is None:
            return None
        X_query = featurize_compound(compound).reshape(1, -1).astype(np.float32)
        pic50 = float(entry["pipeline"].predict(X_query)[0])
        pic50_clamped = max(2.0, min(11.0, pic50))
        ic50_uM = float(10.0 ** (6.0 - pic50_clamped))
        cv = entry.get("scaffold_cv_metrics", {})
        rmse = float(cv.get("rmse", 0.75))
        q90 = float(entry.get("oof_residual_q90") or (1.645 * rmse))
        iv = compute_regression_interval(pic50_clamped, q90, ad_tier="high_confidence")
        p_lo = max(2.0, min(11.0, iv["interval_90"][0]))
        p_hi = max(2.0, min(11.0, iv["interval_90"][1]))
        return {
            "pic50": round(pic50_clamped, 4),
            "ic50_uM": round(ic50_uM, 4),
            "pic50_interval_90": [round(p_lo, 4), round(p_hi, 4)],
            "ic50_interval_90_uM": [round(float(10.0 ** (6.0 - p_hi)), 4), round(float(10.0 ** (6.0 - p_lo)), 4)],
            "model_type": entry["model_type"],
            "scaffold_cv_r2": float(cv.get("r2", 0.0)),
            "scaffold_cv_rmse": rmse,
        }

    @classmethod
    def load(cls, path: Path | str | None = None) -> QsarPic50Registry | None:
        """Load persisted pIC50 regressor bundle (cached by path and mtime) if present."""
        target = Path(path) if path is not None else DEFAULT_PIC50_MODEL_PATH
        if not target.exists():
            return None
        resolved = target.resolve()
        return _load_pic50_registry_cached(str(resolved), resolved.stat().st_mtime_ns)


@lru_cache(maxsize=4)
def _load_pic50_registry_cached(resolved_path: str, _mtime_ns: int) -> QsarPic50Registry:
    payload = joblib.load(resolved_path)
    return QsarPic50Registry(models=payload["models"], metadata=payload.get("metadata", {}))
