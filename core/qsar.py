"""Lightweight scikit-learn QSAR inhibitor classifiers with Murcko scaffold CV & Platt calibration."""

from __future__ import annotations

from dataclasses import dataclass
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from core.chemistry import (
    DEFAULT_MORGAN_BITS,
    StandardizedCompound,
    tanimoto_similarity,
)

DEFAULT_QSAR_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "qsar_inhibitors.joblib"
DEFAULT_QSAR_METRICS_PATH = Path(__file__).resolve().parent.parent / "models" / "qsar_metrics.json"
DEFAULT_QSAR_THRESHOLD = 0.50
DEFAULT_QSAR_AD_TANIMOTO = 0.20
MIN_CLASS_SAMPLES = 15

DESCRIPTOR_KEYS: tuple[str, ...] = (
    "mw",
    "logp",
    "tpsa",
    "hbd",
    "hba",
    "rotatable_bonds",
    "heavy_atoms",
    "qed",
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
    """Build a 2056-dim float32 feature vector (2048 ECFP4 bits + 8 descriptors)."""
    fp_arr = np.zeros((DEFAULT_MORGAN_BITS,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(compound.fingerprint, fp_arr)
    desc_arr = np.array([float(compound.descriptors[k]) for k in DESCRIPTOR_KEYS], dtype=np.float32)
    return np.concatenate([fp_arr, desc_arr])


def murcko_scaffold_smiles(compound: StandardizedCompound) -> str:
    """Return Bemis-Murcko scaffold SMILES (falling back to canonical SMILES if acyclic)."""
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=compound.mol)
    return scaffold if scaffold else compound.canonical_smiles


def build_candidate_pipelines() -> dict[str, Pipeline]:
    """Construct deterministic L2 Logistic Regression and Balanced Random Forest pipelines."""
    n_fp = DEFAULT_MORGAN_BITS
    n_total = n_fp + len(DESCRIPTOR_KEYS)
    preprocessor = ColumnTransformer(
        transformers=[
            ("fp", "passthrough", slice(0, n_fp)),
            ("desc", StandardScaler(), slice(n_fp, n_total)),
        ]
    )
    return {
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


def build_calibrated_pipeline(model_name: str, cv_folds: int = 3) -> CalibratedClassifierCV:
    """Wrap a candidate pipeline in Platt sigmoid probability calibration."""
    base_pipe = build_candidate_pipelines()[model_name]
    return CalibratedClassifierCV(estimator=base_pipe, method="sigmoid", cv=cv_folds)


def scaffold_group_cv_evaluate(
    X: np.ndarray,
    y: np.ndarray,
    scaffolds: Sequence[str],
    n_splits: int = 5,
    threshold: float = DEFAULT_QSAR_THRESHOLD,
) -> dict[str, dict[str, float]]:
    """Evaluate Platt-calibrated classifiers with zero Bemis-Murcko scaffold overlap across folds."""
    unique_scaffolds = sorted(set(scaffolds))
    splits = min(n_splits, len(unique_scaffolds))
    if splits < 2:
        raise ValueError("At least 2 unique scaffolds are required for scaffold GroupKFold CV.")

    gkf = GroupKFold(n_splits=splits)
    groups = np.asarray(scaffolds)
    candidates = build_candidate_pipelines()
    results: dict[str, dict[str, float]] = {}

    for model_name, base_pipeline in candidates.items():
        oof_probs = np.full((len(y),), np.nan, dtype=np.float64)
        for train_idx, val_idx in gkf.split(X, y, groups=groups):
            y_train = y[train_idx]
            n_neg = int(np.sum(y_train == 0))
            n_pos = int(np.sum(y_train == 1))
            min_class = min(n_neg, n_pos)
            if min_class < 1:
                continue
            if min_class >= 4:
                clf = build_calibrated_pipeline(model_name, cv_folds=min(3, min_class))
            else:
                clf = clone(base_pipeline)
            clf.fit(X[train_idx], y_train)
            oof_probs[val_idx] = clf.predict_proba(X[val_idx])[:, 1]

        valid_mask = ~np.isnan(oof_probs)
        y_eval = y[valid_mask]
        probs_eval = oof_probs[valid_mask]
        preds_eval = (probs_eval >= threshold).astype(int)

        if len(np.unique(y_eval)) < 2:
            roc_auc = 0.5
            pr_auc = float(np.mean(y_eval)) if len(y_eval) else 0.0
        else:
            roc_auc = float(roc_auc_score(y_eval, probs_eval))
            pr_auc = float(average_precision_score(y_eval, probs_eval))

        sensitivity = float(recall_score(y_eval, preds_eval, pos_label=1, zero_division=0))
        specificity = float(recall_score(y_eval, preds_eval, pos_label=0, zero_division=0))
        f1 = float(f1_score(y_eval, preds_eval, zero_division=0))
        brier = float(brier_score_loss(y_eval, probs_eval))

        results[model_name] = {
            "roc_auc": round(roc_auc, 4),
            "pr_auc": round(pr_auc, 4),
            "brier_score": round(brier, 4),
            "sensitivity": round(sensitivity, 4),
            "specificity": round(specificity, 4),
            "f1": round(f1, 4),
            "n_oof_evaluated": int(np.sum(valid_mask)),
        }

    return results


@dataclass
class QsarModelRegistry:
    """Container for per-enzyme trained QSAR inhibitor classifiers and train-domain FPs."""

    models: dict[str, dict[str, Any]]
    metadata: dict[str, Any]

    def has_model(self, enzyme_symbol: str) -> bool:
        """Return True if a trained QSAR inhibitor classifier is available for enzyme_symbol."""
        return enzyme_symbol in self.models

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
        prob = float(entry["pipeline"].predict_proba(X_query)[0, 1])

        train_fps_bin: list[bytes] = entry.get("train_fps_bin", [])
        max_sim = 0.0
        for fp_bytes in train_fps_bin:
            train_fp = DataStructs.ExplicitBitVect(fp_bytes)
            sim = tanimoto_similarity(compound.fingerprint, train_fp)
            if sim > max_sim:
                max_sim = sim

        descriptor_bounds: dict[str, tuple[float, float]] = entry.get("descriptor_bounds", {})
        in_descriptor_box = all(
            lo <= float(compound.descriptors[k]) <= hi
            for k, (lo, hi) in descriptor_bounds.items()
        )

        cv_metrics = entry.get("scaffold_cv_metrics", {})
        return {
            "probability": round(prob, 4),
            "model_type": entry["model_type"],
            "scaffold_cv_roc_auc": float(cv_metrics.get("roc_auc", 0.0)),
            "max_train_tanimoto": round(max_sim, 4),
            "in_descriptor_box": in_descriptor_box,
            "in_model_domain": (max_sim >= ad_tanimoto) and in_descriptor_box,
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
