#!/usr/bin/env python3
"""Export static QSAR weights, SMARTS rules, presets, and manifest SHA for ADMETify Web."""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import QED

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.presets import PRESET_EXAMPLES  # noqa: E402
from core.bioactivation import BIOACTIVATION_RULES  # noqa: E402
from core.chemistry import (  # noqa: E402
    ALLOWED_ORGANIC_ATOMIC_NUMS,
    DEFAULT_MORGAN_BITS,
    DEFAULT_MORGAN_RADIUS,
    MAX_MOLECULAR_WEIGHT,
    MIN_HEAVY_ATOMS,
    compute_morgan_fingerprint,
    standardize_smiles,
)
from core.ify_format import (  # noqa: E402
    IFY_FORMAT_ID,
    IFY_SCHEMA_VERSION,
    compute_core_manifest_sha256,
)
from core.ivive import (  # noqa: E402
    DEFAULT_GI_FLUID_VOL_L,
    DEFAULT_KA_PER_H,
    GUT_ENTEROCYTE_BLOOD_FLOW_L_PER_H,
    HEPATIC_BLOOD_FLOW_L_PER_H,
    HERG_SAFETY_MARGIN_MULTIPLIER,
    REFERENCE_DOSE_MG,
    REFERENCE_GUT_LUMEN_UM,
    REFERENCE_UNBOUND_UM,
    STANDARD_BODY_WEIGHT_KG,
)
from core.metabolism import (  # noqa: E402
    MAX_PHASE2_ATTENUATION,
    PHASE1_RULES,
    PHASE2_RULES,
    PHASE2_SATURATION_KM_MG,
)
from core.mixture_engine import (  # noqa: E402
    ALERT_THRESHOLDS,
    BIOACTIVATION_SYNERGY_WEIGHT,
    BIOTRANSFORMATION_INHIBITOR_BASELINE_WEIGHT,
    CONFLICT_IMPACT_WEIGHT,
    CONVERGENT_PATHWAY_WEIGHT,
    DEFAULT_SIMILARITY_THRESHOLD,
    ENGINE_VERSION,
    INDUCTION_CLEARANCE_WEIGHT,
    INDUCER_BASELINE_WEIGHT,
    METABOLITE_BIOACTIVATION_WEIGHT,
    METABOLITE_ENZYME_WEIGHT,
    METABOLITE_MIXTURE_WEIGHT,
    MIN_MIXTURE_AD_CONFIDENCE_WEIGHT,
    MIN_MIXTURE_OCCUPANCY_THRESHOLD,
    MONOTHERAPY_COX1_CAUTION_CAP,
    NOISE_FLOOR_CONTRIBUTION,
    PHASE2_IMPAIRMENT_WEIGHT,
    SUBSTRATE_BASELINE_WEIGHT,
    load_subgraph,
)
from core.physiology import PHYSIOLOGICAL_STATES, TARGET_CLINICAL_HAZARD_WEIGHTS  # noqa: E402
from core.qsar import (  # noqa: E402
    DEFAULT_PIC50_MODEL_PATH,
    DEFAULT_QSAR_AD_TANIMOTO,
    DEFAULT_QSAR_HIGH_CONFIDENCE_TANIMOTO,
    DEFAULT_QSAR_MODEL_PATH,
    DEFAULT_QSAR_THRESHOLD,
    DESCRIPTOR_KEYS,
)
from core.adme_layer import DEFAULT_LAYER_C_MODEL_PATH  # noqa: E402
from core.toxicity_layer import DEFAULT_LAYER_B_MODEL_PATH  # noqa: E402

DEFAULT_WEB_DATA_DIR = ROOT / "web" / "public" / "data"


def _fp_to_u32_words(fp: Any) -> list[int]:
    """Pack a 2048-bit RDKit ExplicitBitVect into 64 little-endian uint32 words."""
    words = [0] * (DEFAULT_MORGAN_BITS // 32)
    for bit in fp.GetOnBits():
        words[bit >> 5] |= 1 << (bit & 31)
    return words


def _append_aligned(buf: bytearray, raw: bytes) -> tuple[int, int]:
    """Append raw bytes to buf on a 4-byte boundary and return (offset, byte_length)."""
    while len(buf) % 4 != 0:
        buf.append(0)
    offset = len(buf)
    buf.extend(raw)
    while len(buf) % 4 != 0:
        buf.append(0)
    return offset, len(raw)


def _pack_tree_forest_blob(estimators: list[Any], *, is_classifier_prob: bool, label: str) -> bytes:
    tree_blob = bytearray()
    for est in estimators:
        t = est.tree_
        n_nodes = int(t.node_count)
        left = np.asarray(t.children_left, dtype=np.int32)
        right = np.asarray(t.children_right, dtype=np.int32)
        feat = np.asarray(t.feature, dtype=np.int32)
        thresh = np.asarray(t.threshold, dtype=np.float32)
        if is_classifier_prob:
            vals = t.value[:, 0, :]
            denom = np.where(vals.sum(axis=1) > 0.0, vals.sum(axis=1), 1.0)
            leaf_val = np.asarray(vals[:, 1] / denom, dtype=np.float32)
        else:
            leaf_val = np.asarray(t.value[:, 0, 0], dtype=np.float32)
        if np.isnan(thresh).any() or np.isnan(leaf_val).any():
            raise ValueError(f"NaN detected in tree forest for {label}")
        tree_blob.extend(struct.pack("<I", n_nodes))
        tree_blob.extend(left.tobytes())
        tree_blob.extend(right.tobytes())
        tree_blob.extend(feat.tobytes())
        tree_blob.extend(thresh.tobytes())
        tree_blob.extend(leaf_val.tobytes())
    return bytes(tree_blob)


def _pack_mlp_layers(mlp: Any, weights_buf: bytearray, label: str) -> dict[str, Any]:
    layer_dims = [int(mlp.coefs_[0].shape[0])] + [int(w.shape[1]) for w in mlp.coefs_]
    w_offsets: list[int] = []
    w_counts: list[int] = []
    b_offsets: list[int] = []
    b_counts: list[int] = []
    for w_mat, b_vec in zip(mlp.coefs_, mlp.intercepts_):
        w_f32 = np.ascontiguousarray(w_mat, dtype=np.float32)
        b_f32 = np.ascontiguousarray(b_vec, dtype=np.float32)
        if np.isnan(w_f32).any() or np.isnan(b_f32).any():
            raise ValueError(f"NaN detected in MLP weights for {label}")
        wo, _ = _append_aligned(weights_buf, w_f32.tobytes())
        bo, _ = _append_aligned(weights_buf, b_f32.tobytes())
        w_offsets.append(wo)
        w_counts.append(int(w_f32.size))
        b_offsets.append(bo)
        b_counts.append(int(b_f32.size))
    return {
        "layer_dims": layer_dims,
        "weights_offsets": w_offsets,
        "weights_counts": w_counts,
        "biases_offsets": b_offsets,
        "biases_counts": b_counts,
    }


def _export_qsar_models(weights_buf: bytearray) -> dict[str, Any]:
    bundle = joblib.load(DEFAULT_QSAR_MODEL_PATH)
    exported: dict[str, Any] = {}

    for symbol, entry in bundle["models"].items():
        model_type = entry["model_type"]
        cal_cv = entry["pipeline"]
        folds_meta: list[dict[str, Any]] = []

        for cc in cal_cv.calibrated_classifiers_:
            pipe = cc.estimator
            prep = pipe.steps[0][1]
            scaler = prep.named_transformers_["desc"]
            clf = pipe.steps[1][1]
            cal = cc.calibrators[0]

            fold_record: dict[str, Any] = {
                "a": float(cal.a_),
                "b": float(cal.b_),
                "scaler_mean": [float(v) for v in scaler.mean_],
                "scaler_scale": [float(v) for v in scaler.scale_],
            }

            if model_type == "logistic_l2":
                coef = np.asarray(clf.coef_[0], dtype=np.float32)
                intercept = np.asarray([float(clf.intercept_[0])], dtype=np.float32)
                if np.isnan(coef).any() or np.isnan(intercept).any():
                    raise ValueError(f"NaN detected in logistic_l2 weights for {symbol}")
                coef_off, coef_len = _append_aligned(weights_buf, coef.tobytes())
                fold_record["coef_offset"] = coef_off
                fold_record["coef_length"] = len(coef)
                fold_record["coef_bytes"] = coef_len
                fold_record["intercept"] = float(intercept[0])
            elif model_type == "random_forest":
                blob = _pack_tree_forest_blob(clf.estimators_, is_classifier_prob=True, label=f"cls:{symbol}")
                forest_off, forest_len = _append_aligned(weights_buf, blob)
                fold_record["n_trees"] = len(clf.estimators_)
                fold_record["forest_offset"] = forest_off
                fold_record["forest_bytes"] = forest_len
            elif model_type == "grad_boost":
                init_p = float(clf.init_.class_prior_[1])
                init_score = float(np.log(np.clip(init_p, 1e-12, 1.0 - 1e-12) / np.clip(1.0 - init_p, 1e-12, 1.0 - 1e-12)))
                ests = list(clf.estimators_.ravel())
                blob = _pack_tree_forest_blob(ests, is_classifier_prob=False, label=f"gb_cls:{symbol}")
                forest_off, forest_len = _append_aligned(weights_buf, blob)
                fold_record["init_score"] = init_score
                fold_record["learning_rate"] = float(clf.learning_rate)
                fold_record["n_trees"] = len(ests)
                fold_record["forest_offset"] = forest_off
                fold_record["forest_bytes"] = forest_len
            elif model_type == "mlp_relu":
                fold_record.update(_pack_mlp_layers(clf, weights_buf, f"mlp_cls:{symbol}"))
            else:
                raise ValueError(f"Unsupported QSAR model type {model_type!r} for {symbol}")

            folds_meta.append(fold_record)

        fp_rows: list[int] = []
        for raw_bin in entry.get("train_fps_bin", []):
            bv = DataStructs.ExplicitBitVect(raw_bin)
            fp_rows.extend(_fp_to_u32_words(bv))
        fp_arr = np.asarray(fp_rows, dtype=np.uint32)
        fps_off, fps_len = _append_aligned(weights_buf, fp_arr.tobytes())

        cv_metrics = entry.get("scaffold_cv_metrics", {})
        exported[symbol] = {
            "model_type": model_type,
            "threshold": float(entry.get("threshold", DEFAULT_QSAR_THRESHOLD)),
            "scaffold_cv_roc_auc": float(cv_metrics.get("roc_auc", 0.0)),
            "scaffold_cv_ece": float(cv_metrics.get("ece", 0.10)),
            "descriptor_bounds": {
                k: [float(v[0]), float(v[1])]
                for k, v in entry.get("descriptor_bounds", {}).items()
            },
            "n_train_fps": len(entry.get("train_fps_bin", [])),
            "fps_offset": fps_off,
            "fps_bytes": fps_len,
            "folds": folds_meta,
        }
    return exported


def _export_regressor_pipeline(pipe: Any, model_type: str, weights_buf: bytearray, label: str) -> dict[str, Any]:
    prep = pipe.steps[0][1]
    scaler = prep.named_transformers_["desc"]
    reg = pipe.steps[1][1]
    rec: dict[str, Any] = {
        "model_type": model_type,
        "scaler_mean": [float(v) for v in scaler.mean_],
        "scaler_scale": [float(v) for v in scaler.scale_],
    }
    if model_type in ("ridge", "tobit_l2"):
        coef = np.asarray(reg.coef_, dtype=np.float32).reshape(-1)
        intercept = float(np.asarray(reg.intercept_).reshape(-1)[0])
        if np.isnan(coef).any() or np.isnan(intercept):
            raise ValueError(f"NaN detected in ridge weights for {label}")
        coef_off, coef_len = _append_aligned(weights_buf, coef.tobytes())
        rec["coef_offset"] = coef_off
        rec["coef_length"] = len(coef)
        rec["coef_bytes"] = coef_len
        rec["intercept"] = intercept
    elif model_type == "rf_regressor":
        blob = _pack_tree_forest_blob(reg.estimators_, is_classifier_prob=False, label=label)
        forest_off, forest_len = _append_aligned(weights_buf, blob)
        rec["n_trees"] = len(reg.estimators_)
        rec["forest_offset"] = forest_off
        rec["forest_bytes"] = forest_len
    elif model_type == "grad_boost_reg":
        init_score = float(np.asarray(reg.init_.constant_).reshape(-1)[0])
        ests = list(reg.estimators_.ravel())
        blob = _pack_tree_forest_blob(ests, is_classifier_prob=False, label=label)
        forest_off, forest_len = _append_aligned(weights_buf, blob)
        rec["init_score"] = init_score
        rec["learning_rate"] = float(reg.learning_rate)
        rec["n_trees"] = len(ests)
        rec["forest_offset"] = forest_off
        rec["forest_bytes"] = forest_len
    elif model_type == "mlp_reg":
        rec.update(_pack_mlp_layers(reg, weights_buf, label))
    else:
        raise ValueError(f"Unsupported regressor model type {model_type!r} for {label}")
    return rec


def _export_pic50_models(weights_buf: bytearray) -> dict[str, Any]:
    if not DEFAULT_PIC50_MODEL_PATH.exists():
        return {}
    bundle = joblib.load(DEFAULT_PIC50_MODEL_PATH)
    exported: dict[str, Any] = {}
    for symbol, entry in bundle["models"].items():
        rec = _export_regressor_pipeline(entry["pipeline"], entry["model_type"], weights_buf, f"pIC50:{symbol}")
        cv = entry.get("scaffold_cv_metrics", {})
        rec["scaffold_cv_r2"] = float(cv.get("r2", 0.0))
        rec["scaffold_cv_rmse"] = float(cv.get("rmse", 0.0))
        rec["oof_residual_q90"] = float(entry.get("oof_residual_q90") or (1.645 * float(cv.get("rmse", 0.75))))
        exported[symbol] = rec
    return exported


def _export_layer_c_models(weights_buf: bytearray) -> dict[str, Any]:
    if not DEFAULT_LAYER_C_MODEL_PATH.exists():
        return {}
    bundle = joblib.load(DEFAULT_LAYER_C_MODEL_PATH)
    exported: dict[str, Any] = {}
    for key, entry in bundle["models"].items():
        fp_rows: list[int] = []
        for raw_bin in entry.get("train_fps_bin", []):
            bv = DataStructs.ExplicitBitVect(raw_bin)
            fp_rows.extend(_fp_to_u32_words(bv))
        fp_arr = np.asarray(fp_rows, dtype=np.uint32)
        fps_off, fps_len = _append_aligned(weights_buf, fp_arr.tobytes())
        cv = entry.get("scaffold_cv_metrics", {})
        reg_rec = _export_regressor_pipeline(entry["pipeline"], entry["model_type"], weights_buf, f"layerC:{key}")
        exported[key] = {
            **reg_rec,
            "unit": entry.get("unit", ""),
            "transform": entry.get("transform", "identity"),
            "descriptor_bounds": {
                k: [float(v[0]), float(v[1])]
                for k, v in entry.get("descriptor_bounds", {}).items()
            },
            "n_train_fps": len(entry.get("train_fps_bin", [])),
            "fps_offset": fps_off,
            "fps_bytes": fps_len,
            "scaffold_cv_metrics": dict(cv),
            "oof_residual_q90": float(entry.get("oof_residual_q90") or (1.645 * float(cv.get("rmse", 0.75)))),
        }
    return exported


def _export_layer_b_models(weights_buf: bytearray) -> dict[str, Any]:
    if not DEFAULT_LAYER_B_MODEL_PATH.exists():
        return {}
    bundle = joblib.load(DEFAULT_LAYER_B_MODEL_PATH)
    exported: dict[str, Any] = {}
    for key, entry in bundle["models"].items():
        task_type = entry["task_type"]
        model_type = entry["model_type"]

        fp_rows: list[int] = []
        for raw_bin in entry.get("train_fps_bin", []):
            bv = DataStructs.ExplicitBitVect(raw_bin)
            fp_rows.extend(_fp_to_u32_words(bv))
        fp_arr = np.asarray(fp_rows, dtype=np.uint32)
        fps_off, fps_len = _append_aligned(weights_buf, fp_arr.tobytes())

        cv = entry.get("scaffold_cv_metrics", {})
        common = {
            "task_type": task_type,
            "model_type": model_type,
            "descriptor_bounds": {
                k: [float(v[0]), float(v[1])]
                for k, v in entry.get("descriptor_bounds", {}).items()
            },
            "n_train_fps": len(entry.get("train_fps_bin", [])),
            "fps_offset": fps_off,
            "fps_bytes": fps_len,
            "scaffold_cv_metrics": dict(cv),
        }

        if task_type == "regression":
            reg_rec = _export_regressor_pipeline(entry["pipeline"], model_type, weights_buf, f"layerB:{key}")
            reg_rec["oof_residual_q90"] = float(entry.get("oof_residual_q90") or (1.645 * float(cv.get("rmse", 0.72))))
            exported[key] = {**common, **reg_rec}
        else:
            cal_cv = entry["pipeline"]
            folds_meta: list[dict[str, Any]] = []
            for cc in cal_cv.calibrated_classifiers_:
                pipe = cc.estimator
                prep = pipe.steps[0][1]
                scaler = prep.named_transformers_["desc"]
                clf = pipe.steps[1][1]
                cal = cc.calibrators[0]
                fold_record: dict[str, Any] = {
                    "a": float(cal.a_),
                    "b": float(cal.b_),
                    "scaler_mean": [float(v) for v in scaler.mean_],
                    "scaler_scale": [float(v) for v in scaler.scale_],
                }
                if model_type == "logistic_l2":
                    coef = np.asarray(clf.coef_[0], dtype=np.float32)
                    intercept = float(clf.intercept_[0])
                    coef_off, coef_len = _append_aligned(weights_buf, coef.tobytes())
                    fold_record["coef_offset"] = coef_off
                    fold_record["coef_length"] = len(coef)
                    fold_record["coef_bytes"] = coef_len
                    fold_record["intercept"] = intercept
                elif model_type == "random_forest":
                    tree_blob = bytearray()
                    for est in clf.estimators_:
                        t = est.tree_
                        n_nodes = int(t.node_count)
                        left = np.asarray(t.children_left, dtype=np.int32)
                        right = np.asarray(t.children_right, dtype=np.int32)
                        feat = np.asarray(t.feature, dtype=np.int32)
                        thresh = np.asarray(t.threshold, dtype=np.float32)
                        vals = t.value[:, 0, :]
                        denom = np.where(vals.sum(axis=1) > 0.0, vals.sum(axis=1), 1.0)
                        leaf_prob = np.asarray(vals[:, 1] / denom, dtype=np.float32)
                        tree_blob.extend(struct.pack("<I", n_nodes))
                        tree_blob.extend(left.tobytes())
                        tree_blob.extend(right.tobytes())
                        tree_blob.extend(feat.tobytes())
                        tree_blob.extend(thresh.tobytes())
                        tree_blob.extend(leaf_prob.tobytes())
                    forest_off, forest_len = _append_aligned(weights_buf, bytes(tree_blob))
                    fold_record["n_trees"] = len(clf.estimators_)
                    fold_record["forest_offset"] = forest_off
                    fold_record["forest_bytes"] = forest_len
                else:
                    raise ValueError(f"Unsupported Layer B classifier {model_type!r} for {key}")
                folds_meta.append(fold_record)
            exported[key] = {
                **common,
                "threshold": float(entry.get("threshold", 0.50)),
                "folds": folds_meta,
            }
    return exported


def _export_subgraph() -> dict[str, Any]:
    subgraph = load_subgraph()
    enriched_enzymes: list[dict[str, Any]] = []
    for enz in subgraph["enzymes"]:
        enz_copy = dict(enz)
        enriched_ligands: list[dict[str, Any]] = []
        for lig in enz.get("reference_ligands", []):
            lig_copy = dict(lig)
            std = standardize_smiles(lig["smiles"], name=lig.get("name", "ligand"))
            fp = compute_morgan_fingerprint(std.mol)
            lig_copy["canonical_smiles"] = std.canonical_smiles
            lig_copy["fp_words"] = _fp_to_u32_words(fp)
            enriched_ligands.append(lig_copy)
        enz_copy["reference_ligands"] = enriched_ligands
        enriched_enzymes.append(enz_copy)
    return {
        "_metadata": subgraph["_metadata"],
        "organs": subgraph["organs"],
        "enzymes": enriched_enzymes,
    }


def export_web_bundle(out_dir: Path | str = DEFAULT_WEB_DATA_DIR) -> tuple[Path, Path]:
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    weights_buf = bytearray()
    qsar_models = _export_qsar_models(weights_buf)
    pic50_models = _export_pic50_models(weights_buf)
    layer_b_models = _export_layer_b_models(weights_buf)
    layer_c_models = _export_layer_c_models(weights_buf)

    bundle_payload: dict[str, Any] = {
        "engine_version": ENGINE_VERSION,
        "ify_format_id": IFY_FORMAT_ID,
        "ify_schema_version": IFY_SCHEMA_VERSION,
        "manifest_sha256": compute_core_manifest_sha256(),
        "constants": {
            "default_similarity_threshold": DEFAULT_SIMILARITY_THRESHOLD,
            "default_morgan_radius": DEFAULT_MORGAN_RADIUS,
            "default_morgan_bits": DEFAULT_MORGAN_BITS,
            "allowed_organic_atomic_nums": sorted(ALLOWED_ORGANIC_ATOMIC_NUMS),
            "min_heavy_atoms": MIN_HEAVY_ATOMS,
            "max_molecular_weight": MAX_MOLECULAR_WEIGHT,
            "perm_charge_n_smarts": "[#7+;H0;!$([#7+]-[O-])]",
            "acidic_group_smarts": "[$([CX3](=O)[OX2H1]),$([SX4](=O)(=O)[OX2H1]),$([PX4](=O)([OX2H1])[OX2H1])]",
            "op_oxon_ache_smarts": "[PX4](=O)(O[#6])(O[#6])O[c]",
            "oh_pattern_smarts": "[OX2H1]",
            "descriptor_keys": list(DESCRIPTOR_KEYS),
            "default_qsar_threshold": DEFAULT_QSAR_THRESHOLD,
            "default_qsar_ad_tanimoto": DEFAULT_QSAR_AD_TANIMOTO,
            "default_qsar_high_confidence_tanimoto": DEFAULT_QSAR_HIGH_CONFIDENCE_TANIMOTO,
            "substrate_baseline_weight": SUBSTRATE_BASELINE_WEIGHT,
            "inducer_baseline_weight": INDUCER_BASELINE_WEIGHT,
            "biotransformation_inhibitor_baseline_weight": BIOTRANSFORMATION_INHIBITOR_BASELINE_WEIGHT,
            "conflict_impact_weight": CONFLICT_IMPACT_WEIGHT,
            "convergent_pathway_weight": CONVERGENT_PATHWAY_WEIGHT,
            "induction_clearance_weight": INDUCTION_CLEARANCE_WEIGHT,
            "bioactivation_synergy_weight": BIOACTIVATION_SYNERGY_WEIGHT,
            "metabolite_enzyme_weight": METABOLITE_ENZYME_WEIGHT,
            "metabolite_bioactivation_weight": METABOLITE_BIOACTIVATION_WEIGHT,
            "metabolite_mixture_weight": METABOLITE_MIXTURE_WEIGHT,
            "phase2_impairment_weight": PHASE2_IMPAIRMENT_WEIGHT,
            "min_mixture_ad_confidence_weight": MIN_MIXTURE_AD_CONFIDENCE_WEIGHT,
            "min_mixture_occupancy_threshold": MIN_MIXTURE_OCCUPANCY_THRESHOLD,
            "noise_floor_contribution": NOISE_FLOOR_CONTRIBUTION,
            "monotherapy_cox1_caution_cap": MONOTHERAPY_COX1_CAUTION_CAP,
            "max_phase2_attenuation": MAX_PHASE2_ATTENUATION,
            "phase2_saturation_km_mg": PHASE2_SATURATION_KM_MG,
            "alert_thresholds": [[float(thr), label] for thr, label in ALERT_THRESHOLDS],
            "target_clinical_hazard_weights": dict(TARGET_CLINICAL_HAZARD_WEIGHTS),
            "ivive": {
                "standard_body_weight_kg": STANDARD_BODY_WEIGHT_KG,
                "hepatic_blood_flow_l_per_h": HEPATIC_BLOOD_FLOW_L_PER_H,
                "gut_enterocyte_blood_flow_l_per_h": GUT_ENTEROCYTE_BLOOD_FLOW_L_PER_H,
                "herg_safety_margin_multiplier": HERG_SAFETY_MARGIN_MULTIPLIER,
                "default_ka_per_h": DEFAULT_KA_PER_H,
                "default_gi_fluid_vol_l": DEFAULT_GI_FLUID_VOL_L,
                "reference_unbound_um": REFERENCE_UNBOUND_UM,
                "reference_gut_lumen_um": REFERENCE_GUT_LUMEN_UM,
                "reference_dose_mg": REFERENCE_DOSE_MG,
            },
        },
        "qed": {
            "weights": list(QED.WEIGHT_MEAN),
            "acceptors_smarts": [Chem.MolToSmarts(m) for m in QED.Acceptors],
            "aliphatic_rings_smarts": Chem.MolToSmarts(QED.AliphaticRings),
            "alerts_smarts": list(QED.StructuralAlertSmarts),
            "ads_parameters": {
                name: {
                    "A": float(p.A),
                    "B": float(p.B),
                    "C": float(p.C),
                    "D": float(p.D),
                    "E": float(p.E),
                    "F": float(p.F),
                    "DMAX": float(p.DMAX),
                }
                for name, p in QED.adsParameters.items()
            },
        },
        "subgraph": _export_subgraph(),
        "physiological_states": {
            state_id: {
                **profile.to_dict(),
                "organ_risk_multiplier_triples": [
                    [enz_sym, organ_id, float(mult)]
                    for (enz_sym, organ_id), mult in profile.organ_risk_multipliers.items()
                ],
            }
            for state_id, profile in PHYSIOLOGICAL_STATES.items()
        },
        "bioactivation_rules": [
            {
                "alert_id": r.alert_id,
                "name": r.name,
                "smarts": r.smarts,
                "reactive_metabolite": r.reactive_metabolite,
                "primary_enzymes": list(r.primary_enzymes),
                "target_organs": dict(r.target_organs),
                "mechanism_note": r.mechanism_note,
                "literature_reference": r.literature_reference,
                "data_status": r.data_status,
            }
            for r in BIOACTIVATION_RULES
        ],
        "phase1_rules": [
            {
                "rule_id": r.rule_id,
                "name": r.name,
                "smarts": r.smarts,
                "primary_enzymes": list(r.primary_enzymes),
                "empirical_probability": float(r.empirical_probability),
                "mechanism_note": r.mechanism_note,
                "literature_reference": r.literature_reference,
                "data_status": r.data_status,
            }
            for r in PHASE1_RULES
        ],
        "phase2_rules": [
            {
                "rule_id": r.rule_id,
                "name": r.name,
                "smarts": r.smarts,
                "primary_enzymes": list(r.primary_enzymes),
                "conjugation_type": r.conjugation_type,
                "detoxification_factor": float(r.detoxification_factor),
                "is_saturable": bool(r.is_saturable),
                "is_potentially_reactive_conjugate": bool(r.is_potentially_reactive_conjugate),
                "mechanism_note": r.mechanism_note,
                "literature_reference": r.literature_reference,
            }
            for r in PHASE2_RULES
        ],
        "presets": {k: dict(v) for k, v in PRESET_EXAMPLES.items()},
        "qsar_models": qsar_models,
        "pic50_models": pic50_models,
        "layer_b_models": layer_b_models,
        "layer_c_models": layer_c_models,
    }

    bundle_path = target_dir / "admetify_bundle.json"
    weights_path = target_dir / "admetify_weights.bin"
    bundle_path.write_text(json.dumps(bundle_payload, separators=(",", ":")), encoding="utf-8")
    weights_path.write_bytes(bytes(weights_buf))
    return bundle_path, weights_path


def main() -> int:
    bundle_path, weights_path = export_web_bundle()
    print(f"Exported {bundle_path.name}: {bundle_path.stat().st_size / 1024:.1f} KiB")
    print(f"Exported {weights_path.name}: {weights_path.stat().st_size / (1024 * 1024):.2f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
