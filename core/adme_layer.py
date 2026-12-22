"""Layer C core quantitative ADME endpoints (Solubility, Caco-2, PPBR, Hepatocyte CLint)."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from rdkit import DataStructs

from core.chemistry import StandardizedCompound
from core.qsar import (
    DEFAULT_QSAR_AD_TANIMOTO,
    classify_ad_confidence,
    compute_regression_interval,
    featurize_compound,
)

DEFAULT_LAYER_C_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "layer_c_adme.joblib"
DEFAULT_LAYER_C_METRICS_PATH = Path(__file__).resolve().parent.parent / "models" / "layer_c_metrics.json"


def _categorize_solubility(log_s: float) -> str:
    if log_s >= -2.0:
        return "high"
    if log_s >= -4.0:
        return "moderate"
    return "poor"


def _categorize_caco2(log_papp: float) -> str:
    if log_papp >= -5.15:
        return "high"
    if log_papp >= -5.70:
        return "moderate"
    return "low"


def _categorize_ppbr(ppbr_pct: float) -> str:
    if ppbr_pct >= 95.0:
        return "very_high"
    if ppbr_pct >= 85.0:
        return "high"
    if ppbr_pct >= 50.0:
        return "moderate"
    return "low"


def _categorize_clearance(clint: float) -> str:
    if clint >= 50.0:
        return "high"
    if clint >= 10.0:
        return "moderate"
    return "low"


@dataclass
class CoreAdmeRegistry:
    """Registry for Layer C quantitative ADME QSAR regressors (TDC open benchmarks)."""

    models: dict[str, dict[str, Any]]
    metadata: dict[str, Any]
    _decoded_fps_cache: dict[str, list[Any]] = field(default_factory=dict, init=False, repr=False)

    def _get_decoded_train_fps(self, key: str) -> list[Any]:
        cached = self._decoded_fps_cache.get(key)
        if cached is not None:
            return cached
        entry = self.models[key]
        decoded = [DataStructs.ExplicitBitVect(b) for b in entry.get("train_fps_bin", [])]
        self._decoded_fps_cache[key] = decoded
        return decoded

    def _compute_ad(
        self,
        key: str,
        compound: StandardizedCompound,
        ad_tanimoto: float = DEFAULT_QSAR_AD_TANIMOTO,
    ) -> tuple[float, bool, str]:
        entry = self.models[key]
        train_fps = self._get_decoded_train_fps(key)
        if train_fps:
            max_sim = float(max(DataStructs.BulkTanimotoSimilarity(compound.fingerprint, train_fps)))
        else:
            max_sim = 0.0
        bounds: dict[str, tuple[float, float]] = entry.get("descriptor_bounds", {})
        in_box = all(lo <= float(compound.descriptors[k]) <= hi for k, (lo, hi) in bounds.items())
        tier = classify_ad_confidence(max_sim, in_box, ad_tanimoto=ad_tanimoto)
        return round(max_sim, 4), (max_sim >= ad_tanimoto and in_box), tier

    def predict_compound(self, compound: StandardizedCompound) -> dict[str, Any]:
        """Predict quantitative Solubility, Caco-2, PPBR, and Hepatocyte CLint with 90% PIs."""
        X_query = featurize_compound(compound).reshape(1, -1).astype(np.float32)
        out: dict[str, Any] = {}

        if "solubility_aqsoldb" in self.models:
            e = self.models["solubility_aqsoldb"]
            val = float(e["pipeline"].predict(X_query)[0])
            max_sim, in_dom, tier = self._compute_ad("solubility_aqsoldb", compound)
            cv = e.get("scaffold_cv_metrics", {})
            q90 = float(e.get("oof_residual_q90") or (1.645 * float(cv.get("rmse", 1.2))))
            iv = compute_regression_interval(val, q90, ad_tier=tier)
            out["solubility_aqsoldb"] = {
                "log_s": round(val, 4),
                "unit": "log10(mol/L)",
                "interval_90": iv["interval_90"],
                "category": _categorize_solubility(val),
                "model_type": e["model_type"],
                "scaffold_cv_r2": float(cv.get("r2", 0.0)),
                "scaffold_cv_rmse": float(cv.get("rmse", 0.0)),
                "max_train_tanimoto": max_sim,
                "in_model_domain": in_dom,
                "ad_confidence_tier": tier,
            }

        if "caco2_wang" in self.models:
            e = self.models["caco2_wang"]
            val = float(e["pipeline"].predict(X_query)[0])
            max_sim, in_dom, tier = self._compute_ad("caco2_wang", compound)
            cv = e.get("scaffold_cv_metrics", {})
            q90 = float(e.get("oof_residual_q90") or (1.645 * float(cv.get("rmse", 0.55))))
            iv = compute_regression_interval(val, q90, ad_tier=tier)
            out["caco2_wang"] = {
                "log_papp": round(val, 4),
                "unit": "log10(cm/s)",
                "interval_90": iv["interval_90"],
                "category": _categorize_caco2(val),
                "model_type": e["model_type"],
                "scaffold_cv_r2": float(cv.get("r2", 0.0)),
                "scaffold_cv_rmse": float(cv.get("rmse", 0.0)),
                "max_train_tanimoto": max_sim,
                "in_model_domain": in_dom,
                "ad_confidence_tier": tier,
            }

        if "ppbr_az" in self.models:
            e = self.models["ppbr_az"]
            raw = float(e["pipeline"].predict(X_query)[0])
            val = max(0.0, min(99.9, raw))
            max_sim, in_dom, tier = self._compute_ad("ppbr_az", compound)
            cv = e.get("scaffold_cv_metrics", {})
            q90 = float(e.get("oof_residual_q90") or (1.645 * float(cv.get("rmse", 18.0))))
            iv = compute_regression_interval(val, q90, ad_tier=tier)
            lo = max(0.0, min(99.9, iv["interval_90"][0]))
            hi = max(0.0, min(99.9, iv["interval_90"][1]))
            out["ppbr_az"] = {
                "ppbr_percent": round(val, 2),
                "derived_fup": round(max(0.001, (100.0 - val) / 100.0), 4),
                "unit": "%",
                "interval_90": [round(lo, 2), round(hi, 2)],
                "category": _categorize_ppbr(val),
                "model_type": e["model_type"],
                "scaffold_cv_r2": float(cv.get("r2", 0.0)),
                "scaffold_cv_rmse": float(cv.get("rmse", 0.0)),
                "max_train_tanimoto": max_sim,
                "in_model_domain": in_dom,
                "ad_confidence_tier": tier,
            }

        if "clearance_hepatocyte_az" in self.models:
            e = self.models["clearance_hepatocyte_az"]
            y_log = float(e["pipeline"].predict(X_query)[0])
            clint = max(0.0, (10.0 ** max(-0.5, min(4.0, y_log))) - 1.0)
            max_sim, in_dom, tier = self._compute_ad("clearance_hepatocyte_az", compound)
            cv = e.get("scaffold_cv_metrics", {})
            q90 = float(e.get("oof_residual_q90") or (1.645 * float(cv.get("rmse", 0.55))))
            iv = compute_regression_interval(y_log, q90, ad_tier=tier)
            lo_cl = max(0.0, (10.0 ** max(-0.5, min(4.0, iv["interval_90"][0]))) - 1.0)
            hi_cl = max(0.0, (10.0 ** max(-0.5, min(4.0, iv["interval_90"][1]))) - 1.0)
            out["clearance_hepatocyte_az"] = {
                "clint_uL_min_1e6cells": round(clint, 2),
                "log10_clint_plus1": round(y_log, 4),
                "unit": "uL/min/10^6 cells",
                "interval_90_clint": [round(lo_cl, 2), round(hi_cl, 2)],
                "interval_90_log": iv["interval_90"],
                "category": _categorize_clearance(clint),
                "model_type": e["model_type"],
                "scaffold_cv_r2": float(cv.get("r2", 0.0)),
                "scaffold_cv_rmse": float(cv.get("rmse", 0.0)),
                "max_train_tanimoto": max_sim,
                "in_model_domain": in_dom,
                "ad_confidence_tier": tier,
            }

        return out

    @classmethod
    def load(cls, path: Path | str | None = None) -> CoreAdmeRegistry | None:
        """Load persisted Layer C ADME bundle (cached by path and mtime) if present."""
        target = Path(path) if path is not None else DEFAULT_LAYER_C_MODEL_PATH
        if not target.exists():
            return None
        resolved = target.resolve()
        return _load_layer_c_cached(str(resolved), resolved.stat().st_mtime_ns)


@lru_cache(maxsize=4)
def _load_layer_c_cached(resolved_path: str, _mtime_ns: int) -> CoreAdmeRegistry:
    payload = joblib.load(resolved_path)
    return CoreAdmeRegistry(models=payload["models"], metadata=payload.get("metadata", {}))
