"""Layer B broad systemic & genotoxicity QSAR screening (AMES, LD50/GHS, ClinTox)."""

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
    compute_classifier_uncertainty,
    compute_regression_interval,
    featurize_compound,
)

DEFAULT_LAYER_B_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "layer_b_toxicity.joblib"
DEFAULT_LAYER_B_METRICS_PATH = Path(__file__).resolve().parent.parent / "models" / "layer_b_metrics.json"


def ghs_class_from_ld50(ld50_mg_kg: float) -> tuple[int, str]:
    """Map predicted rat oral LD50 (mg/kg) to UN GHS Acute Oral Toxicity Category I-VI."""
    val = float(ld50_mg_kg)
    if val <= 5.0:
        return 1, "GHS I (Fatal if swallowed, <=5 mg/kg)"
    if val <= 50.0:
        return 2, "GHS II (Fatal if swallowed, 5-50 mg/kg)"
    if val <= 300.0:
        return 3, "GHS III (Toxic if swallowed, 50-300 mg/kg)"
    if val <= 2000.0:
        return 4, "GHS IV (Harmful if swallowed, 300-2000 mg/kg)"
    if val <= 5000.0:
        return 5, "GHS V (May be harmful, 2000-5000 mg/kg)"
    return 6, "GHS VI (Non-toxic acute oral, >5000 mg/kg)"


@dataclass
class BroadToxicityRegistry:
    """Registry for Layer B systemic & genotoxicity QSAR models (AMES, LD50_Zhu, ClinTox)."""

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
        """Run AMES mutagenicity, acute oral LD50/GHS, and ClinTox screening for one compound."""
        X_query = featurize_compound(compound).reshape(1, -1).astype(np.float32)
        result: dict[str, Any] = {}
        flags: list[str] = []

        if "ames" in self.models:
            entry = self.models["ames"]
            pipe = entry["pipeline"]
            cal_clfs = getattr(pipe, "calibrated_classifiers_", None)
            if cal_clfs:
                fold_probs = [float(cc.predict_proba(X_query)[0, 1]) for cc in cal_clfs]
                prob = float(np.mean(fold_probs))
            else:
                prob = float(pipe.predict_proba(X_query)[0, 1])
                fold_probs = [prob]
            thr = float(entry.get("threshold", 0.55))
            max_sim, in_dom, tier = self._compute_ad("ames", compound)
            positive = prob >= thr and in_dom
            ece = float(entry.get("scaffold_cv_metrics", {}).get("ece", 0.10))
            unc = compute_classifier_uncertainty(fold_probs, tier, target_ece=ece)
            result["ames"] = {
                "probability": round(prob, 4),
                "threshold": round(thr, 4),
                "positive": bool(positive),
                "model_type": entry["model_type"],
                "scaffold_cv_roc_auc": float(entry.get("scaffold_cv_metrics", {}).get("roc_auc", 0.0)),
                "scaffold_cv_ece": round(ece, 4),
                "max_train_tanimoto": max_sim,
                "in_model_domain": in_dom,
                "ad_confidence_tier": tier,
                **unc,
            }
            if positive:
                flags.append(f"Ames mutagenicity alert (p={prob:.2f}, {tier})")

        if "ld50_zhu" in self.models:
            entry = self.models["ld50_zhu"]
            neg_log_mol_kg = float(entry["pipeline"].predict(X_query)[0])
            mw = max(float(compound.descriptors.get("mw", 200.0)), 16.0)
            ld50_mg_kg = float((10.0 ** (-neg_log_mol_kg)) * mw * 1000.0)
            ghs_class, ghs_label = ghs_class_from_ld50(ld50_mg_kg)
            max_sim, in_dom, tier = self._compute_ad("ld50_zhu", compound)
            cv_m = entry.get("scaffold_cv_metrics", {})
            rmse = float(cv_m.get("rmse", 0.72))
            q90 = float(entry.get("oof_residual_q90") or (1.645 * rmse))
            iv = compute_regression_interval(neg_log_mol_kg, q90, ad_tier=tier)
            nl_lo, nl_hi = iv["interval_90"]
            ld50_lo = float((10.0 ** (-nl_hi)) * mw * 1000.0)
            ld50_hi = float((10.0 ** (-nl_lo)) * mw * 1000.0)
            severe_acute = (ghs_class <= 2 and in_dom) or (ghs_class == 3 and tier == "high_confidence")
            result["ld50"] = {
                "neg_log10_mol_kg": round(neg_log_mol_kg, 4),
                "ld50_mg_kg": round(ld50_mg_kg, 1),
                "ld50_interval_90_mg_kg": [round(ld50_lo, 1), round(ld50_hi, 1)],
                "ghs_class": ghs_class,
                "ghs_label": ghs_label,
                "acute_toxic_flag": bool(severe_acute),
                "model_type": entry["model_type"],
                "scaffold_cv_r2": float(cv_m.get("r2", 0.0)),
                "scaffold_cv_spearman": float(cv_m.get("spearman", 0.0)),
                "max_train_tanimoto": max_sim,
                "in_model_domain": in_dom,
                "ad_confidence_tier": tier,
            }
            if severe_acute:
                flags.append(f"Acute oral toxicity GHS-{ghs_class} (LD50~{ld50_mg_kg:.0f} mg/kg, {tier})")

        if "clintox" in self.models:
            entry = self.models["clintox"]
            pipe = entry["pipeline"]
            cal_clfs = getattr(pipe, "calibrated_classifiers_", None)
            if cal_clfs:
                fold_probs = [float(cc.predict_proba(X_query)[0, 1]) for cc in cal_clfs]
                prob = float(np.mean(fold_probs))
            else:
                prob = float(pipe.predict_proba(X_query)[0, 1])
                fold_probs = [prob]
            thr = float(entry.get("threshold", 0.50))
            max_sim, in_dom, tier = self._compute_ad("clintox", compound)
            positive = prob >= max(0.45, thr) and in_dom
            ece = float(entry.get("scaffold_cv_metrics", {}).get("ece", 0.10))
            unc = compute_classifier_uncertainty(fold_probs, tier, target_ece=ece)
            result["clintox"] = {
                "probability": round(prob, 4),
                "threshold": round(max(0.45, thr), 4),
                "positive": bool(positive),
                "model_type": entry["model_type"],
                "scaffold_cv_roc_auc": float(entry.get("scaffold_cv_metrics", {}).get("roc_auc", 0.0)),
                "scaffold_cv_ece": round(ece, 4),
                "max_train_tanimoto": max_sim,
                "in_model_domain": in_dom,
                "ad_confidence_tier": tier,
                **unc,
            }
            if positive:
                flags.append(f"FDA clinical toxicity alert (ClinTox p={prob:.2f}, {tier})")

        result["has_broad_toxicity_flag"] = bool(flags)
        result["flags"] = flags
        return result

    @classmethod
    def load(cls, path: Path | str | None = None) -> BroadToxicityRegistry | None:
        """Load persisted Layer B toxicity bundle (cached by path and mtime) if present."""
        target = Path(path) if path is not None else DEFAULT_LAYER_B_MODEL_PATH
        if not target.exists():
            return None
        resolved = target.resolve()
        return _load_layer_b_cached(str(resolved), resolved.stat().st_mtime_ns)


@lru_cache(maxsize=4)
def _load_layer_b_cached(resolved_path: str, _mtime_ns: int) -> BroadToxicityRegistry:
    payload = joblib.load(resolved_path)
    return BroadToxicityRegistry(models=payload["models"], metadata=payload.get("metadata", {}))
