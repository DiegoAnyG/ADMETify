"""Deterministic, auditable rule engine for single-compound and mixture organ risk."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

from rdkit import Chem

from core.admet_bridge import AdmetBridge, AdmetPrediction
from core.bioactivation import (
    BioactivationAlert,
    MedicinalChemistryAlert,
    detect_bioactivation_alerts,
    detect_medicinal_chemistry_alerts,
)
from core.chemistry import (
    InvalidSmilesError,
    StandardizedCompound,
    inspect_stereochemistry,
    match_reference_ligands,
    standardize_batch,
)
from core.metabolism import (
    Phase2ConjugationProfile,
    SimulatedMetabolite,
    assess_phase2_conjugation,
    simulate_phase1_metabolites,
)
from core.physiology import (
    PhysiologicalStateProfile,
    effective_enzyme_organs,
    get_physiological_state,
)
from core.ivive import (
    IviveExposure,
    compute_organ_unbound_uM,
    estimate_ivive_exposure,
    normalize_route,
)
from core.qsar import (
    DEFAULT_QSAR_HIGH_CONFIDENCE_TANIMOTO,
    DEFAULT_QSAR_THRESHOLD,
    QsarModelRegistry,
    QsarPic50Registry,
    classify_ad_confidence,
    compute_fractional_occupancy,
)
from core.adme_layer import CoreAdmeRegistry
from core.toxicity_layer import BroadToxicityRegistry

ENGINE_VERSION = "2.1.0"
DEFAULT_SUBGRAPH_PATH = Path(__file__).resolve().parent.parent / "data" / "enzymes_subgraph.json"
DEFAULT_SIMILARITY_THRESHOLD = 0.25

# Neutral aryl/heteroaryl organophosphate oxon Ser203 covalent phosphorylators (Ecobichon 1996).
_OP_OXON_ACHE_SMARTS = Chem.MolFromSmarts("[P;X4](=O)([O,S;H0;!$([O-])])([O,S;H0;!$([O-])])O[c]")

# Weighting constants kept explicit for auditability.
SUBSTRATE_BASELINE_WEIGHT = 0.15
INDUCER_BASELINE_WEIGHT = 0.45
BIOTRANSFORMATION_INHIBITOR_BASELINE_WEIGHT = 0.40
CONFLICT_IMPACT_WEIGHT = 0.65
CONVERGENT_PATHWAY_WEIGHT = 0.20
INDUCTION_CLEARANCE_WEIGHT = 0.40
BIOACTIVATION_SYNERGY_WEIGHT = 0.65
METABOLITE_ENZYME_WEIGHT = 0.70
METABOLITE_BIOACTIVATION_WEIGHT = 1.0
METABOLITE_MIXTURE_WEIGHT = 0.55
PHASE2_IMPAIRMENT_WEIGHT = 0.45
MIN_MIXTURE_AD_CONFIDENCE_WEIGHT = 0.25
MIN_MIXTURE_OCCUPANCY_THRESHOLD = 0.10  # FDA I/Ki >= 0.11 clinical DDI floor for dosed convergence
NOISE_FLOOR_CONTRIBUTION = 0.10
MONOTHERAPY_COX1_CAUTION_CAP = 0.55

ALERT_THRESHOLDS: tuple[tuple[float, str], ...] = (
    (0.75, "critical"),
    (0.50, "high"),
    (0.25, "moderate"),
    (0.0, "low"),
)


def classify_alert(score: float) -> str:
    """Map a bounded [0.0, 1.0] organ risk score to an alert tier."""
    for threshold, label in ALERT_THRESHOLDS:
        if score >= threshold:
            return label
    return "low"


def combine_risks(contributions: Sequence[float]) -> float:
    """Combine risk contributions via order-independent probabilistic union in [0, 1]."""
    if not contributions:
        return 0.0
    survival = 1.0
    for value in contributions:
        bounded = max(0.0, min(1.0, float(value)))
        survival *= 1.0 - bounded
    return round(max(0.0, min(1.0, 1.0 - survival)), 4)


def combine_risks_with_floor(
    contributions: Sequence[float],
    floor: float = NOISE_FLOOR_CONTRIBUTION,
) -> float:
    """Combine risks with smooth quadratic attenuation below ``floor`` to suppress micro-noise stacking.

    Continuous and strictly monotonic across ``floor`` (no step discontinuity):
    - ``v >= floor`` -> ``v`` unchanged
    - ``v < floor``  -> ``v * (v / floor)``
    """
    if not contributions:
        return 0.0
    eff = [
        max(0.0, min(1.0, float(v)))
        if float(v) >= floor
        else max(0.0, min(1.0, float(v))) * (max(0.0, min(1.0, float(v))) / max(floor, 1e-6))
        for v in contributions
    ]
    return combine_risks(eff)


def load_subgraph(path: Path | str | None = None) -> dict[str, Any]:
    """Load and validate the metabolic enzyme subgraph JSON."""
    target = Path(path) if path is not None else DEFAULT_SUBGRAPH_PATH
    with target.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    if not isinstance(data, dict):
        raise ValueError("Subgraph JSON root must be an object.")
    for required_key in ("_metadata", "organs", "enzymes"):
        if required_key not in data:
            raise ValueError(f"Subgraph JSON missing required key: {required_key!r}")

    organs = data["organs"]
    if not isinstance(organs, dict) or not organs:
        raise ValueError("Subgraph 'organs' must be a non-empty mapping.")

    enzymes = data["enzymes"]
    if not isinstance(enzymes, list) or not enzymes:
        raise ValueError("Subgraph 'enzymes' must be a non-empty list.")

    for enz in enzymes:
        symbol = enz.get("symbol", "<unknown>")
        enz_organs = enz.get("organs", {})
        if not isinstance(enz_organs, dict) or not enz_organs:
            raise ValueError(f"Enzyme {symbol!r} must define a non-empty 'organs' map.")
        for organ_id, weight in enz_organs.items():
            if organ_id not in organs:
                raise ValueError(f"Enzyme {symbol!r} references unknown organ {organ_id!r}.")
            if not (0.0 <= float(weight) <= 1.0):
                raise ValueError(
                    f"Enzyme {symbol!r} organ weight for {organ_id!r} must be in [0, 1], got {weight}."
                )

    return data


class MixtureEngine:
    """Deterministic multi-organ enzyme perturbation and mixture interaction engine."""

    def __init__(
        self,
        subgraph: dict[str, Any] | None = None,
        admet_bridge: AdmetBridge | None = None,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        qsar_registry: QsarModelRegistry | None = None,
        pic50_registry: QsarPic50Registry | None = None,
        broad_toxicity_registry: BroadToxicityRegistry | None = None,
        core_adme_registry: CoreAdmeRegistry | None = None,
        use_qsar: bool = True,
        qsar_threshold: float | None = None,
        simulate_metabolites: bool = True,
        simulate_phase2: bool = True,
        max_metabolites_per_compound: int = 6,
        physiological_state: str = "healthy_basal",
    ) -> None:
        if not (0.0 <= similarity_threshold <= 1.0):
            raise ValueError("similarity_threshold must be between 0.0 and 1.0.")
        if qsar_threshold is not None and not (0.0 <= qsar_threshold <= 1.0):
            raise ValueError("qsar_threshold must be between 0.0 and 1.0.")
        if max_metabolites_per_compound < 1:
            raise ValueError("max_metabolites_per_compound must be >= 1.")
        get_physiological_state(physiological_state)
        self.subgraph = subgraph if subgraph is not None else load_subgraph()
        self.admet_bridge = admet_bridge if admet_bridge is not None else AdmetBridge()
        self.similarity_threshold = similarity_threshold
        self.use_qsar = use_qsar
        self.qsar_threshold = qsar_threshold
        self.simulate_metabolites = simulate_metabolites
        self.simulate_phase2 = simulate_phase2
        self.max_metabolites_per_compound = max_metabolites_per_compound
        self.physiological_state = physiological_state
        if use_qsar and qsar_registry is None:
            self.qsar_registry = QsarModelRegistry.load()
        else:
            self.qsar_registry = qsar_registry
        if use_qsar and pic50_registry is None:
            self.pic50_registry = QsarPic50Registry.load()
        else:
            self.pic50_registry = pic50_registry
        if broad_toxicity_registry is None:
            self.broad_toxicity_registry = BroadToxicityRegistry.load()
        else:
            self.broad_toxicity_registry = broad_toxicity_registry
        if core_adme_registry is None:
            self.core_adme_registry = CoreAdmeRegistry.load()
        else:
            self.core_adme_registry = core_adme_registry

    @staticmethod
    def _effective_adme_factor(
        admet: AdmetPrediction,
        adme_gate: str,
        use_adme_gates: bool,
        state: PhysiologicalStateProfile,
    ) -> float:
        if not use_adme_gates:
            return 1.0
        base = float(admet.access_factors[adme_gate])
        mult = float(state.adme_gate_multipliers.get(adme_gate, 1.0))
        return min(1.0, base * mult)

    @staticmethod
    def _action_weight(role: str, action: str) -> float:
        if role == "biotransformation":
            if action == "substrate":
                return SUBSTRATE_BASELINE_WEIGHT
            if action == "inducer":
                return INDUCER_BASELINE_WEIGHT
            if action == "inhibitor":
                return BIOTRANSFORMATION_INHIBITOR_BASELINE_WEIGHT
        return 1.0

    def _score_compound_on_enzyme(
        self,
        *,
        cmpd: StandardizedCompound,
        idx: int,
        enz: dict[str, Any],
        admet: AdmetPrediction,
        effective_use_qsar: bool,
        out_qsar_ad: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Score a single standardized molecule against one enzyme using Tanimoto, QSAR, and ADMET."""
        symbol = enz["symbol"]
        ref_ligands: list[dict[str, Any]] = enz.get("reference_ligands", [])
        matches = match_reference_ligands(
            cmpd,
            ref_ligands,
            threshold=self.similarity_threshold,
        )
        best_by_action: dict[str, dict[str, Any]] = {}
        qsar_active = (
            effective_use_qsar
            and self.qsar_registry is not None
            and self.qsar_registry.has_model(symbol)
        )

        if qsar_active:
            best_probe_inh_sim = 0.0
            for match in matches:
                if match.action == "inhibitor":
                    if match.data_status == "fda_probe_curated" and match.similarity > best_probe_inh_sim:
                        best_probe_inh_sim = match.similarity
                    continue
                if match.action not in best_by_action:
                    best_by_action[match.action] = {
                        "compound_idx": idx,
                        "compound_name": cmpd.name,
                        "canonical_smiles": cmpd.canonical_smiles,
                        "action": match.action,
                        "affinity_score": match.similarity,
                        "matched_ligand": match.ligand_name,
                        "matched_ligand_smiles": match.ligand_smiles,
                        "source_method": "ecfp4_tanimoto",
                        "data_status": match.data_status,
                        "ad_confidence_tier": "reference_similarity",
                        "ad_confidence_weight": 1.0,
                    }

            qsar_pred = self.qsar_registry.predict_inhibitor_prob(symbol, cmpd)
            assert qsar_pred is not None
            if out_qsar_ad is not None:
                out_qsar_ad[symbol] = qsar_pred
            active_threshold = (
                float(qsar_pred.get("threshold", DEFAULT_QSAR_THRESHOLD))
                if self.qsar_threshold is None
                else self.qsar_threshold
            )
            near_exact_probe = best_probe_inh_sim >= 0.85
            qsar_hit = qsar_pred["in_model_domain"] and qsar_pred["probability"] >= active_threshold
            if qsar_hit or near_exact_probe:
                affinity = (
                    max(qsar_pred["probability"], best_probe_inh_sim)
                    if near_exact_probe
                    else qsar_pred["probability"]
                )
                best_by_action["inhibitor"] = {
                    "compound_idx": idx,
                    "compound_name": cmpd.name,
                    "canonical_smiles": cmpd.canonical_smiles,
                    "action": "inhibitor",
                    "affinity_score": float(affinity),
                    "decision_threshold": round(active_threshold, 4),
                    "max_train_tanimoto": qsar_pred["max_train_tanimoto"],
                    "ad_confidence_tier": (
                        "high_confidence"
                        if near_exact_probe
                        else qsar_pred.get("ad_confidence_tier", "borderline_extrapolation")
                    ),
                    "ad_confidence_weight": (
                        1.0
                        if near_exact_probe
                        else float(qsar_pred.get("ad_confidence_weight", 1.0))
                    ),
                    "matched_ligand": (
                        f"QSAR:{qsar_pred['model_type']} "
                        f"(CV-AUC={qsar_pred['scaffold_cv_roc_auc']:.2f}, "
                        f"maxSim={qsar_pred['max_train_tanimoto']:.2f}, "
                        f"thr={active_threshold:.2f})"
                    ),
                    "matched_ligand_smiles": "",
                    "source_method": (
                        "qsar_classifier+fda_probe" if near_exact_probe else "qsar_classifier"
                    ),
                    "data_status": "chembl_qsar_model",
                }
        else:
            for match in matches:
                if match.action not in best_by_action:
                    best_by_action[match.action] = {
                        "compound_idx": idx,
                        "compound_name": cmpd.name,
                        "canonical_smiles": cmpd.canonical_smiles,
                        "action": match.action,
                        "affinity_score": match.similarity,
                        "matched_ligand": match.ligand_name,
                        "matched_ligand_smiles": match.ligand_smiles,
                        "source_method": "ecfp4_tanimoto",
                        "data_status": match.data_status,
                        "ad_confidence_tier": "reference_similarity",
                        "ad_confidence_weight": 1.0,
                    }

        if (
            symbol == "AChE"
            and _OP_OXON_ACHE_SMARTS is not None
            and cmpd.mol.HasSubstructMatch(_OP_OXON_ACHE_SMARTS)
        ):
            existing_inh = best_by_action.get("inhibitor")
            if existing_inh is None or float(existing_inh.get("affinity_score", 0.0)) < 0.85:
                best_by_action["inhibitor"] = {
                    "compound_idx": idx,
                    "compound_name": cmpd.name,
                    "canonical_smiles": cmpd.canonical_smiles,
                    "action": "inhibitor",
                    "affinity_score": 0.85,
                    "matched_ligand": "OP-oxon Ser203 phosphorylator (P=O aryl triester)",
                    "matched_ligand_smiles": "",
                    "source_method": "covalent_warhead_smarts",
                    "data_status": "mechanistic_covalent_rule",
                    "ad_confidence_tier": "high_confidence",
                    "ad_confidence_weight": 1.0,
                }

        ml_cyp_prob = admet.cyp_inhibition_probs.get(symbol)
        if ml_cyp_prob is not None and ml_cyp_prob >= self.similarity_threshold:
            existing_inh = best_by_action.get("inhibitor")
            if existing_inh is None:
                best_by_action["inhibitor"] = {
                    "compound_idx": idx,
                    "compound_name": cmpd.name,
                    "canonical_smiles": cmpd.canonical_smiles,
                    "action": "inhibitor",
                    "affinity_score": float(ml_cyp_prob),
                    "matched_ligand": f"admet_ai:{symbol}_Veith",
                    "matched_ligand_smiles": "",
                    "source_method": "admet_ai",
                    "data_status": admet.data_status,
                    "ad_confidence_tier": "ml_bridge",
                }
            elif ml_cyp_prob > existing_inh["affinity_score"]:
                existing_inh["affinity_score"] = float(ml_cyp_prob)
                existing_inh["source_method"] = "ecfp4_tanimoto+admet_ai"

        return best_by_action

    def evaluate(
        self,
        inputs: Iterable[str | tuple[str, str] | dict[str, Any]],
        strict: bool = False,
        use_adme_gates: bool = True,
        use_qsar: bool | None = None,
        simulate_metabolites: bool | None = None,
        simulate_phase2: bool | None = None,
        physiological_state: str | None = None,
        default_dose_mg: float | None = None,
        default_route: str = "oral",
    ) -> dict[str, Any]:
        """Evaluate SMILES inputs across enzymes, bioactivation, Phase I/II metabolism, IVIVE, and organs."""
        effective_use_qsar = self.use_qsar if use_qsar is None else use_qsar
        effective_simulate_metabolites = (
            self.simulate_metabolites if simulate_metabolites is None else simulate_metabolites
        )
        effective_simulate_phase2 = (
            self.simulate_phase2 if simulate_phase2 is None else simulate_phase2
        )
        active_state = get_physiological_state(
            self.physiological_state if physiological_state is None else physiological_state
        )
        default_route_norm = normalize_route(default_route)
        if default_dose_mg is not None and float(default_dose_mg) <= 0.0:
            raise ValueError(f"default_dose_mg must be positive, got {default_dose_mg!r}.")

        raw_list = list(inputs)
        valid_compounds: list[StandardizedCompound] = []
        invalid_entries: list[dict[str, str]] = []
        valid_dosing_specs: list[tuple[float | None, str]] = []

        for raw_idx, raw_item in enumerate(raw_list):
            item_dose = None if default_dose_mg is None else float(default_dose_mg)
            item_route = default_route_norm
            if isinstance(raw_item, dict):
                if raw_item.get("dose_mg") is not None:
                    item_dose = float(raw_item["dose_mg"])
                if raw_item.get("route") is not None:
                    item_route = normalize_route(str(raw_item["route"]))

            batch_valid, batch_invalid = standardize_batch([raw_item])
            if batch_valid:
                cmpd_v = batch_valid[0]
                has_explicit_name = (
                    (isinstance(raw_item, tuple) and len(raw_item) == 2 and raw_item[0] is not None and bool(str(raw_item[0]).strip()))
                    or (isinstance(raw_item, dict) and raw_item.get("name") is not None and bool(str(raw_item.get("name")).strip()))
                )
                if not has_explicit_name:
                    cmpd_v = StandardizedCompound(
                        name=f"Compound {raw_idx + 1}",
                        input_smiles=cmpd_v.input_smiles,
                        canonical_smiles=cmpd_v.canonical_smiles,
                        mol=cmpd_v.mol,
                        fingerprint=cmpd_v.fingerprint,
                        descriptors=cmpd_v.descriptors,
                        applicability_domain=cmpd_v.applicability_domain,
                    )
                valid_compounds.append(cmpd_v)
                valid_dosing_specs.append((item_dose, item_route))
            elif batch_invalid:
                inv_entry = dict(batch_invalid[0])
                if inv_entry.get("name") == "Compound 1":
                    inv_entry["name"] = f"Compound {raw_idx + 1}"
                invalid_entries.append(inv_entry)

        if strict and invalid_entries:
            raise InvalidSmilesError(invalid_entries[0]["error"])

        in_domain_compounds: list[StandardizedCompound] = []
        in_domain_dosing: list[tuple[float | None, str]] = []
        out_of_domain_entries: list[dict[str, Any]] = []
        applicability_domain_warnings: list[str] = []

        for cmpd, dosing_spec in zip(valid_compounds, valid_dosing_specs):
            if cmpd.applicability_domain.get("in_domain", True):
                in_domain_compounds.append(cmpd)
                in_domain_dosing.append(dosing_spec)
            else:
                reasons = cmpd.applicability_domain.get("reasons", [])
                out_of_domain_entries.append(cmpd.to_dict())
                applicability_domain_warnings.append(
                    f"{cmpd.name} ({cmpd.canonical_smiles}) excluded from scoring: "
                    + "; ".join(reasons)
                )

        parent_admet_list = self.admet_bridge.predict_batch(in_domain_compounds)
        admet_by_idx: dict[int, AdmetPrediction] = {
            idx: pred for idx, pred in enumerate(parent_admet_list)
        }
        exposure_by_idx: dict[int, IviveExposure] = {
            idx: estimate_ivive_exposure(
                cmpd,
                admet_by_idx[idx],
                dose_mg=in_domain_dosing[idx][0],
                route=in_domain_dosing[idx][1],
                physiological_state=active_state,
            )
            for idx, cmpd in enumerate(in_domain_compounds)
        }
        bioactivation_by_idx: dict[int, list[BioactivationAlert]] = {
            idx: detect_bioactivation_alerts(cmpd) for idx, cmpd in enumerate(in_domain_compounds)
        }
        medchem_alerts_by_idx: dict[int, list[MedicinalChemistryAlert]] = {
            idx: detect_medicinal_chemistry_alerts(cmpd) for idx, cmpd in enumerate(in_domain_compounds)
        }
        qsar_ad_by_idx: dict[int, dict[str, dict[str, Any]]] = {
            idx: {} for idx in range(len(in_domain_compounds))
        }
        stereochemistry_by_idx: dict[int, dict[str, Any]] = {
            idx: inspect_stereochemistry(cmpd.mol) for idx, cmpd in enumerate(in_domain_compounds)
        }
        stereochemistry_warnings: list[str] = []
        for idx, cmpd in enumerate(in_domain_compounds):
            stereo_info = stereochemistry_by_idx[idx]
            if stereo_info["has_unassigned_stereocenters"]:
                stereochemistry_warnings.append(
                    f"{cmpd.name} has {stereo_info['unassigned_centers']} unassigned chiral "
                    "center(s); enantiomers can exhibit divergent efficacy or toxicity "
                    "(e.g., (S)- vs. (R)-thalidomide). Provide explicit isomeric SMILES (@/@@) "
                    "for stereoselective screening."
                )

        organs_meta: dict[str, dict[str, Any]] = self.subgraph["organs"]
        enzymes: list[dict[str, Any]] = self.subgraph["enzymes"]

        organ_contributions: dict[str, list[dict[str, Any]]] = {oid: [] for oid in organs_meta}
        mixture_interactions: list[dict[str, Any]] = []
        compound_hits: list[dict[str, Any]] = []
        parent_affinity_lookup: dict[tuple[int, str, str], float] = {}
        parent_hits_by_idx: dict[int, dict[str, dict[str, dict[str, Any]]]] = {
            idx: {} for idx in range(len(in_domain_compounds))
        }

        for enz in enzymes:
            symbol = enz["symbol"]
            role = enz["role"]
            uniprot_id = enz["uniprot_id"]
            enz_organs: dict[str, float] = effective_enzyme_organs(symbol, enz["organs"], active_state)
            clearance_mult = (
                float(active_state.clearance_vulnerability_multipliers.get(symbol, 1.0))
                if role == "biotransformation"
                else 1.0
            )

            per_enzyme_hits: dict[int, dict[str, dict[str, Any]]] = {}

            for idx, cmpd in enumerate(in_domain_compounds):
                admet = admet_by_idx[idx]
                best_by_action = self._score_compound_on_enzyme(
                    cmpd=cmpd,
                    idx=idx,
                    enz=enz,
                    admet=admet,
                    effective_use_qsar=effective_use_qsar,
                    out_qsar_ad=qsar_ad_by_idx[idx],
                )

                if best_by_action:
                    per_enzyme_hits[idx] = best_by_action
                    parent_hits_by_idx[idx][symbol] = best_by_action

                for action, hit in sorted(best_by_action.items()):
                    action_weight = self._action_weight(role, action)
                    if role == "biotransformation" and action == "substrate":
                        action_weight *= clearance_mult
                    parent_affinity_lookup[(idx, symbol, action)] = float(hit["affinity_score"])

                    pic50_pred = (
                        self.pic50_registry.predict_pic50(symbol, cmpd)
                        if (
                            effective_use_qsar
                            and self.pic50_registry is not None
                            and action == "inhibitor"
                            and "qsar_classifier" in str(hit.get("source_method", ""))
                        )
                        else None
                    )

                    hit_record: dict[str, Any] = {
                        "compound": cmpd.name,
                        "canonical_smiles": cmpd.canonical_smiles,
                        "enzyme": symbol,
                        "uniprot_id": uniprot_id,
                        "role": role,
                        "action": action,
                        "affinity_score": round(hit["affinity_score"], 4),
                        "matched_ligand": hit["matched_ligand"],
                        "source_method": hit["source_method"],
                        "data_status": hit["data_status"],
                        "ad_confidence_tier": hit.get("ad_confidence_tier", "reference_similarity"),
                        "ad_confidence_weight": round(float(hit.get("ad_confidence_weight", 1.0)), 4),
                        "max_train_tanimoto": hit.get("max_train_tanimoto"),
                    }
                    if pic50_pred is not None:
                        hit_record["predicted_pic50"] = pic50_pred["pic50"]
                        hit_record["predicted_ic50_uM"] = pic50_pred["ic50_uM"]
                    compound_hits.append(hit_record)

                    ad_conf_weight = float(hit.get("ad_confidence_weight", 1.0))
                    exp_obj = exposure_by_idx[idx]
                    max_theta_hit: float | None = None
                    for organ_id, tissue_weight in enz_organs.items():
                        adme_gate = organs_meta[organ_id]["adme_gate"]
                        adme_factor = self._effective_adme_factor(
                            admet, adme_gate, use_adme_gates, active_state
                        )
                        organ_mult = float(active_state.organ_risk_multipliers.get((symbol, organ_id), 1.0))
                        ivive_scale = exp_obj.scale_for_organ(organ_id)

                        organ_c_u = (
                            compute_organ_unbound_uM(exp_obj, admet.access_factors, organ_id)
                            if (pic50_pred is not None and exp_obj.dose_mg is not None)
                            else None
                        )
                        theta_val: float | None = None
                        if pic50_pred is not None and organ_c_u is not None:
                            theta_val = compute_fractional_occupancy(organ_c_u, pic50_pred["ic50_uM"], symbol)
                            max_theta_hit = theta_val if max_theta_hit is None else max(max_theta_hit, theta_val)
                            score = (
                                theta_val
                                * action_weight
                                * float(tissue_weight)
                                * organ_mult
                                * ad_conf_weight
                            )
                            if symbol == "COX-1":
                                score = min(MONOTHERAPY_COX1_CAUTION_CAP, score)
                        else:
                            score = (
                                hit["affinity_score"]
                                * action_weight
                                * float(tissue_weight)
                                * adme_factor
                                * organ_mult
                                * ivive_scale
                                * ad_conf_weight
                            )
                            if symbol == "COX-1" and exp_obj.dose_mg is not None:
                                score = min(MONOTHERAPY_COX1_CAUTION_CAP, score)

                        contrib_entry: dict[str, Any] = {
                            "rule": "single_compound_enzyme_perturbation",
                            "compounds": [cmpd.name],
                            "canonical_smiles": [cmpd.canonical_smiles],
                            "enzyme": symbol,
                            "uniprot_id": uniprot_id,
                            "enzyme_role": role,
                            "mechanism": action,
                            "matched_ligand": hit["matched_ligand"],
                            "affinity_score": round(hit["affinity_score"], 4),
                            "action_weight": round(action_weight, 4),
                            "tissue_weight": round(float(tissue_weight), 4),
                            "adme_gate": adme_gate,
                            "adme_factor": round(adme_factor, 4),
                            "ivive_scale": round(ivive_scale, 4),
                            "ad_confidence_tier": hit.get("ad_confidence_tier", "reference_similarity"),
                            "ad_confidence_weight": round(ad_conf_weight, 4),
                            "contribution": round(min(1.0, score), 4),
                            "source_method": hit["source_method"],
                            "data_status": hit["data_status"],
                        }
                        if pic50_pred is not None:
                            contrib_entry["predicted_pic50"] = pic50_pred["pic50"]
                            contrib_entry["predicted_ic50_uM"] = pic50_pred["ic50_uM"]
                        if organ_c_u is not None and theta_val is not None:
                            contrib_entry["organ_unbound_uM"] = round(organ_c_u, 4)
                            contrib_entry["fractional_occupancy"] = round(theta_val, 4)
                        organ_contributions[organ_id].append(contrib_entry)
                    if max_theta_hit is not None:
                        hit["max_fractional_occupancy"] = round(max_theta_hit, 4)

            if len(in_domain_compounds) >= 2 and len(per_enzyme_hits) >= 2:
                self._apply_mixture_rules(
                    enz=enz,
                    enz_organs=enz_organs,
                    per_enzyme_hits=per_enzyme_hits,
                    in_domain_compounds=in_domain_compounds,
                    admet_by_idx=admet_by_idx,
                    bioactivation_by_idx=bioactivation_by_idx,
                    organs_meta=organs_meta,
                    organ_contributions=organ_contributions,
                    mixture_interactions=mixture_interactions,
                    use_adme_gates=use_adme_gates,
                    active_state=active_state,
                    exposure_by_idx=exposure_by_idx,
                )

        def _inhibited_phase2_for(target_idx: int) -> tuple[dict[str, float], dict[str, tuple[int, float]]]:
            inhibited: dict[str, float] = {}
            inhibitor_sources: dict[str, tuple[int, float]] = {}
            for other_idx in range(len(in_domain_compounds)):
                if other_idx == target_idx:
                    continue
                ugt_inh = parent_hits_by_idx[other_idx].get("UGT1A1", {}).get("inhibitor")
                if ugt_inh is not None:
                    ugt_adw = float(ugt_inh.get("ad_confidence_weight", 1.0))
                    if ugt_adw < MIN_MIXTURE_AD_CONFIDENCE_WEIGHT:
                        continue
                    eff_aff = float(ugt_inh["affinity_score"]) * ugt_adw
                    if eff_aff > inhibited.get("UGT1A1", -1.0):
                        inhibited["UGT1A1"] = eff_aff
                        inhibitor_sources["UGT1A1"] = (other_idx, eff_aff)
            return inhibited, inhibitor_sources

        phase2_by_idx: dict[int, Phase2ConjugationProfile] = {}
        for idx, cmpd in enumerate(in_domain_compounds):
            inhibited_map, inh_sources = _inhibited_phase2_for(idx)
            if effective_simulate_phase2:
                p2 = assess_phase2_conjugation(
                    cmpd,
                    inhibited_enzymes=inhibited_map,
                    capacity_scale=active_state.phase2_capacity_scale,
                    dose_mg=exposure_by_idx[idx].dose_mg,
                )
            else:
                p2 = Phase2ConjugationProfile(
                    canonical_smiles=cmpd.canonical_smiles,
                    matched_rules=(),
                    primary_enzymes=(),
                    impaired_enzymes=(),
                    raw_detoxification_capacity=0.0,
                    capped_detoxification_capacity=0.0,
                    retention_factor=1.0,
                )
            phase2_by_idx[idx] = p2

            admet = admet_by_idx[idx]
            parent_exp = exposure_by_idx[idx]
            for alert in bioactivation_by_idx[idx]:
                for organ_id, severity in alert.target_organs.items():
                    if organ_id not in organs_meta:
                        continue
                    adme_gate = organs_meta[organ_id]["adme_gate"]
                    adme_factor = self._effective_adme_factor(
                        admet, adme_gate, use_adme_gates, active_state
                    )
                    ivive_scale = parent_exp.scale_for_organ(organ_id)
                    dili_mult = parent_exp.dili_dose_burden_multiplier if organ_id == "organ-liver" else 1.0
                    contrib = min(
                        1.0,
                        float(severity) * p2.retention_factor * adme_factor * ivive_scale * dili_mult,
                    )
                    organ_contributions[organ_id].append(
                        {
                            "rule": "reactive_metabolite_bioactivation",
                            "compounds": [cmpd.name],
                            "canonical_smiles": [cmpd.canonical_smiles],
                            "enzyme": ", ".join(alert.primary_enzymes) or "DIRECT_ELECTROPHILE",
                            "uniprot_id": "N/A",
                            "enzyme_role": "bioactivation",
                            "mechanism": alert.reactive_metabolite,
                            "matched_ligand": alert.alert_id,
                            "affinity_score": round(float(severity), 4),
                            "action_weight": round(p2.retention_factor, 4),
                            "phase2_retention_factor": round(p2.retention_factor, 4),
                            "tissue_weight": 1.0,
                            "adme_gate": adme_gate,
                            "adme_factor": round(adme_factor, 4),
                            "ivive_scale": round(ivive_scale * dili_mult, 4),
                            "contribution": round(contrib, 4),
                            "source_method": "smarts_bioactivation",
                            "data_status": alert.data_status,
                        }
                    )

            if effective_simulate_phase2 and p2.impaired_enzymes and bioactivation_by_idx[idx]:
                for enz_sym in p2.impaired_enzymes:
                    inh_idx, inh_aff = inh_sources[enz_sym]
                    inh_cmpd = in_domain_compounds[inh_idx]
                    alert_ids = [a.alert_id for a in bioactivation_by_idx[idx]]
                    hepatic_adme = (
                        math.sqrt(
                            self._effective_adme_factor(
                                admet_by_idx[inh_idx], "hepatic_access", use_adme_gates, active_state
                            )
                            * self._effective_adme_factor(
                                admet, "hepatic_access", use_adme_gates, active_state
                            )
                        )
                        if use_adme_gates
                        else 1.0
                    )
                    pair_hepatic_ivive = math.sqrt(
                        exposure_by_idx[inh_idx].scale_for_organ("organ-liver")
                        * parent_exp.scale_for_organ("organ-liver")
                    )
                    impair_score = min(
                        1.0, inh_aff * PHASE2_IMPAIRMENT_WEIGHT * hepatic_adme * pair_hepatic_ivive
                    )
                    mixture_interactions.append(
                        {
                            "type": "phase2_conjugation_impairment",
                            "rule": "mixture_phase2_conjugation_impairment",
                            "enzyme": enz_sym,
                            "uniprot_id": "P22309" if enz_sym == "UGT1A1" else "N/A",
                            "inhibitor_compound": inh_cmpd.name,
                            "inhibitor_smiles": inh_cmpd.canonical_smiles,
                            "inhibitor_similarity": round(inh_aff, 4),
                            "substrate_compound": cmpd.name,
                            "substrate_smiles": cmpd.canonical_smiles,
                            "bioactivation_alert_ids": alert_ids,
                            "affected_organs": ["organ-liver"],
                            "severity_index": round(impair_score, 4),
                            "rationale": (
                                f"{inh_cmpd.name} inhibits {enz_sym}, impairing Phase II conjugation "
                                f"of {cmpd.name} ({', '.join(alert_ids)}) and increasing reactive-intermediate retention."
                            ),
                            "data_status": "literature_phase2_smarts",
                        }
                    )
                    organ_contributions["organ-liver"].append(
                        {
                            "rule": "mixture_phase2_conjugation_impairment",
                            "compounds": [inh_cmpd.name, cmpd.name],
                            "canonical_smiles": [inh_cmpd.canonical_smiles, cmpd.canonical_smiles],
                            "enzyme": enz_sym,
                            "uniprot_id": "P22309" if enz_sym == "UGT1A1" else "N/A",
                            "enzyme_role": "phase2_conjugation",
                            "mechanism": "phase2_detoxification_impairment",
                            "matched_ligand": f"{enz_sym} + {', '.join(alert_ids)}",
                            "affinity_score": round(inh_aff, 4),
                            "action_weight": PHASE2_IMPAIRMENT_WEIGHT,
                            "tissue_weight": 1.0,
                            "adme_gate": "hepatic_access",
                            "adme_factor": round(hepatic_adme, 4),
                            "ivive_scale": round(pair_hepatic_ivive, 4),
                            "contribution": round(impair_score, 4),
                            "source_method": "phase2_impairment_rule",
                            "data_status": "literature_phase2_smarts",
                        }
                    )

        metabolites_output: list[dict[str, Any]] = []
        metabolite_hits: list[dict[str, Any]] = []
        metabolite_bioactivation_count = 0
        metabolite_activation_hit_count = 0
        simulated_records_by_parent: dict[int, list[dict[str, Any]]] = {
            idx: [] for idx in range(len(in_domain_compounds))
        }

        if effective_simulate_metabolites:
            simulated_by_parent: dict[int, list[SimulatedMetabolite]] = {
                parent_idx: simulate_phase1_metabolites(
                    parent_cmpd,
                    max_generations=1,
                    max_metabolites=self.max_metabolites_per_compound,
                )
                for parent_idx, parent_cmpd in enumerate(in_domain_compounds)
            }
            all_met_compounds = [
                met.compound
                for parent_idx in range(len(in_domain_compounds))
                for met in simulated_by_parent[parent_idx]
            ]
            if all_met_compounds:
                self.admet_bridge.predict_batch(all_met_compounds)

            for parent_idx, parent_cmpd in enumerate(in_domain_compounds):
                parent_alert_ids = {a.alert_id for a in bioactivation_by_idx[parent_idx]}
                parent_precursor_enzymes = {
                    enz
                    for alert in bioactivation_by_idx[parent_idx]
                    if alert.primary_enzymes
                    for enz in alert.primary_enzymes
                }
                inhibited_for_parent, inh_sources_for_parent = _inhibited_phase2_for(parent_idx)
                simulated = simulated_by_parent[parent_idx]
                for met_idx, met in enumerate(simulated):
                    met_admet = self.admet_bridge.predict(met.compound)
                    met_alerts = detect_bioactivation_alerts(met.compound)
                    new_alerts = [a for a in met_alerts if a.alert_id not in parent_alert_ids]
                    metabolite_bioactivation_count += len(new_alerts)
                    if effective_simulate_phase2:
                        met_phase2 = assess_phase2_conjugation(
                            met.compound,
                            inhibited_enzymes=inhibited_for_parent,
                            capacity_scale=active_state.phase2_capacity_scale,
                            dose_mg=exposure_by_idx[parent_idx].dose_mg,
                        )
                    else:
                        met_phase2 = Phase2ConjugationProfile(
                            canonical_smiles=met.canonical_smiles,
                            matched_rules=(),
                            primary_enzymes=(),
                            impaired_enzymes=(),
                            raw_detoxification_capacity=0.0,
                            capped_detoxification_capacity=0.0,
                            retention_factor=1.0,
                        )

                    parent_exp = exposure_by_idx[parent_idx]
                    is_covered_by_parent_precursor = bool(
                        parent_precursor_enzymes.intersection(met.primary_enzymes)
                    )
                    if not is_covered_by_parent_precursor:
                        for alert in new_alerts:
                            for organ_id, severity in alert.target_organs.items():
                                if organ_id not in organs_meta:
                                    continue
                                adme_gate = organs_meta[organ_id]["adme_gate"]
                                adme_factor = self._effective_adme_factor(
                                    met_admet, adme_gate, use_adme_gates, active_state
                                )
                                ivive_scale = parent_exp.scale_for_organ(organ_id)
                                dili_mult = (
                                    parent_exp.dili_dose_burden_multiplier
                                    if organ_id == "organ-liver"
                                    else 1.0
                                )
                                eff_weight = round(
                                    met.formation_probability
                                    * METABOLITE_BIOACTIVATION_WEIGHT
                                    * met_phase2.retention_factor,
                                    4,
                                )
                                contrib = min(
                                    1.0,
                                    float(severity) * eff_weight * adme_factor * ivive_scale * dili_mult,
                                )
                                organ_contributions[organ_id].append(
                                    {
                                        "rule": "phase1_metabolite_bioactivation",
                                        "compounds": [f"{met.parent_name} -> {met.rule_id}"],
                                        "canonical_smiles": [met.canonical_smiles],
                                        "enzyme": ", ".join(met.primary_enzymes) or "PHASE1_METABOLISM",
                                        "uniprot_id": "N/A",
                                        "enzyme_role": "bioactivation",
                                        "mechanism": alert.reactive_metabolite,
                                        "matched_ligand": alert.alert_id,
                                        "affinity_score": round(float(severity), 4),
                                        "action_weight": eff_weight,
                                        "phase2_retention_factor": round(met_phase2.retention_factor, 4),
                                        "tissue_weight": 1.0,
                                        "adme_gate": adme_gate,
                                        "adme_factor": round(adme_factor, 4),
                                        "ivive_scale": round(ivive_scale * dili_mult, 4),
                                        "contribution": round(contrib, 4),
                                        "source_method": "phase1_metabolite_smarts",
                                        "data_status": met.data_status,
                                    }
                                )

                    novel_activations: list[str] = []
                    novel_or_gained_hits: dict[tuple[str, str], dict[str, Any]] = {}
                    for enz in enzymes:
                        symbol = enz["symbol"]
                        role = enz["role"]
                        uniprot_id = enz["uniprot_id"]
                        enz_organs = effective_enzyme_organs(symbol, enz["organs"], active_state)
                        clearance_mult = (
                            float(active_state.clearance_vulnerability_multipliers.get(symbol, 1.0))
                            if role == "biotransformation"
                            else 1.0
                        )

                        met_by_action = self._score_compound_on_enzyme(
                            cmpd=met.compound,
                            idx=met_idx,
                            enz=enz,
                            admet=met_admet,
                            effective_use_qsar=effective_use_qsar,
                        )
                        for action, hit in sorted(met_by_action.items()):
                            parent_aff = parent_affinity_lookup.get((parent_idx, symbol, action))
                            is_novel = parent_aff is None
                            is_potency_gain = (
                                parent_aff is not None
                                and hit["affinity_score"] >= parent_aff + 0.02
                            )
                            if is_novel or is_potency_gain:
                                metabolite_activation_hit_count += 1
                                novel_activations.append(f"{symbol} ({action})")
                                novel_or_gained_hits[(symbol, action)] = {
                                    "hit": hit,
                                    "enzyme": symbol,
                                    "role": role,
                                    "uniprot_id": uniprot_id,
                                    "enz_organs": enz_organs,
                                    "is_novel": is_novel,
                                }

                            metabolite_hits.append(
                                {
                                    "parent_compound": met.parent_name,
                                    "metabolite_name": met.metabolite_name,
                                    "canonical_smiles": met.canonical_smiles,
                                    "rule_id": met.rule_id,
                                    "formation_probability": met.formation_probability,
                                    "enzyme": symbol,
                                    "uniprot_id": uniprot_id,
                                    "role": role,
                                    "action": action,
                                    "affinity_score": round(hit["affinity_score"], 4),
                                    "matched_ligand": hit["matched_ligand"],
                                    "source_method": hit["source_method"],
                                    "data_status": hit["data_status"],
                                    "is_novel_activation": is_novel,
                                }
                            )

                            if is_novel or is_potency_gain:
                                base_action_weight = self._action_weight(role, action)
                                if role == "biotransformation" and action == "substrate":
                                    base_action_weight *= clearance_mult
                                eff_met_weight = (
                                    base_action_weight
                                    * met.formation_probability
                                    * METABOLITE_ENZYME_WEIGHT
                                )
                                ad_conf_weight = float(hit.get("ad_confidence_weight", 1.0))
                                met_pic50_pred = (
                                    self.pic50_registry.predict_pic50(symbol, met.compound)
                                    if (
                                        effective_use_qsar
                                        and self.pic50_registry is not None
                                        and action == "inhibitor"
                                        and "qsar_classifier" in str(hit.get("source_method", ""))
                                        and parent_exp.dose_mg is not None
                                    )
                                    else None
                                )
                                max_met_theta: float | None = None
                                for organ_id, tissue_weight in enz_organs.items():
                                    adme_gate = organs_meta[organ_id]["adme_gate"]
                                    adme_factor = self._effective_adme_factor(
                                        met_admet, adme_gate, use_adme_gates, active_state
                                    )
                                    organ_mult = float(
                                        active_state.organ_risk_multipliers.get((symbol, organ_id), 1.0)
                                    )
                                    ivive_scale = parent_exp.scale_for_organ(organ_id)
                                    met_c_u = (
                                        compute_organ_unbound_uM(parent_exp, met_admet.access_factors, organ_id)
                                        if met_pic50_pred is not None
                                        else None
                                    )
                                    met_theta: float | None = None
                                    if met_pic50_pred is not None and met_c_u is not None:
                                        met_theta = compute_fractional_occupancy(
                                            met_c_u, met_pic50_pred["ic50_uM"], symbol
                                        )
                                        max_met_theta = (
                                            met_theta
                                            if max_met_theta is None
                                            else max(max_met_theta, met_theta)
                                        )
                                        score = (
                                            met_theta
                                            * eff_met_weight
                                            * float(tissue_weight)
                                            * organ_mult
                                            * ad_conf_weight
                                        )
                                    else:
                                        score = (
                                            hit["affinity_score"]
                                            * eff_met_weight
                                            * float(tissue_weight)
                                            * adme_factor
                                            * organ_mult
                                            * ivive_scale
                                            * ad_conf_weight
                                        )
                                    met_contrib: dict[str, Any] = {
                                        "rule": "phase1_metabolite_enzyme_perturbation",
                                        "compounds": [f"{met.parent_name} -> {met.rule_id}"],
                                        "canonical_smiles": [met.canonical_smiles],
                                        "enzyme": symbol,
                                        "uniprot_id": uniprot_id,
                                        "enzyme_role": role,
                                        "mechanism": f"metabolite_{action}",
                                        "matched_ligand": hit["matched_ligand"],
                                        "affinity_score": round(hit["affinity_score"], 4),
                                        "action_weight": round(eff_met_weight, 4),
                                        "tissue_weight": round(float(tissue_weight), 4),
                                        "adme_gate": adme_gate,
                                        "adme_factor": round(adme_factor, 4),
                                        "ivive_scale": round(ivive_scale, 4),
                                        "ad_confidence_tier": hit.get("ad_confidence_tier", "reference_similarity"),
                                        "ad_confidence_weight": round(ad_conf_weight, 4),
                                        "contribution": round(min(1.0, score), 4),
                                        "source_method": f"phase1_metabolite+{hit['source_method']}",
                                        "data_status": hit["data_status"],
                                    }
                                    if met_pic50_pred is not None and met_c_u is not None and met_theta is not None:
                                        met_contrib["predicted_pic50"] = met_pic50_pred["pic50"]
                                        met_contrib["predicted_ic50_uM"] = met_pic50_pred["ic50_uM"]
                                        met_contrib["organ_unbound_uM"] = round(met_c_u, 4)
                                        met_contrib["fractional_occupancy"] = round(met_theta, 4)
                                    organ_contributions[organ_id].append(met_contrib)
                                if max_met_theta is not None:
                                    hit["max_fractional_occupancy"] = round(max_met_theta, 4)

                    simulated_records_by_parent[parent_idx].append(
                        {
                            "met": met,
                            "met_admet": met_admet,
                            "met_phase2": met_phase2,
                            "new_alerts": new_alerts,
                            "novel_or_gained_hits": novel_or_gained_hits,
                            "inhibited_sources": inh_sources_for_parent,
                        }
                    )

                    met_payload = met.to_dict(
                        bioactivation_alerts=met_alerts,
                        new_bioactivation_alert_ids=[a.alert_id for a in new_alerts],
                        novel_enzyme_activations=novel_activations,
                    )
                    met_payload["phase2_conjugation"] = met_phase2.to_dict()
                    metabolites_output.append(met_payload)

            if len(in_domain_compounds) >= 2:
                self._apply_metabolite_mixture_rules(
                    enzymes=enzymes,
                    in_domain_compounds=in_domain_compounds,
                    admet_by_idx=admet_by_idx,
                    parent_hits_by_idx=parent_hits_by_idx,
                    simulated_records_by_parent=simulated_records_by_parent,
                    organs_meta=organs_meta,
                    organ_contributions=organ_contributions,
                    mixture_interactions=mixture_interactions,
                    use_adme_gates=use_adme_gates,
                    effective_simulate_phase2=effective_simulate_phase2,
                    active_state=active_state,
                    exposure_by_idx=exposure_by_idx,
                )

        organs_output: dict[str, Any] = {}
        for organ_id, meta in organs_meta.items():
            contribs = sorted(
                organ_contributions[organ_id],
                key=lambda item: (
                    -item["contribution"],
                    item["enzyme"],
                    item["rule"],
                    ",".join(item["canonical_smiles"]),
                ),
            )
            organ_score = combine_risks_with_floor(
                [c["contribution"] for c in contribs],
                floor=NOISE_FLOOR_CONTRIBUTION,
            )
            organs_output[organ_id] = {
                "organ_id": organ_id,
                "label": meta["label"],
                "physiological_system": meta["physiological_system"],
                "adme_gate": meta["adme_gate"],
                "score": organ_score,
                "alert_level": classify_alert(organ_score),
                "contribution_count": len(contribs),
                "contributions": contribs,
            }

        mixture_interactions.sort(
            key=lambda item: (
                item["type"],
                item["enzyme"],
                ",".join(item.get("affected_organs", [])),
                str(item.get("inhibitor_smiles", item.get("inducer_smiles", ""))),
                str(item.get("substrate_smiles", item.get("metabolite_smiles", ""))),
                ",".join(item.get("canonical_smiles", [])),
            )
        )
        compound_hits.sort(
            key=lambda item: (-item["affinity_score"], item["enzyme"], item["canonical_smiles"], item["action"])
        )
        metabolite_hits.sort(
            key=lambda item: (
                -(item["affinity_score"] * item["formation_probability"]),
                item["enzyme"],
                item["canonical_smiles"],
                item["action"],
            )
        )

        highest_organ_id = max(
            organs_output.keys(),
            key=lambda oid: (organs_output[oid]["score"], oid),
        )
        max_organ_score = organs_output[highest_organ_id]["score"]

        model_ad_summaries: dict[int, dict[str, Any]] = {}
        model_ad_warnings: list[str] = []
        for idx, cmpd in enumerate(in_domain_compounds):
            ad_map = qsar_ad_by_idx[idx]
            if ad_map:
                best_target, best_info = max(
                    ad_map.items(),
                    key=lambda kv: (float(kv[1].get("max_train_tanimoto", 0.0)), kv[0]),
                )
                max_sim_panel = float(best_info["max_train_tanimoto"])
                high_targets = sorted(
                    t for t, v in ad_map.items() if v.get("ad_confidence_tier") == "high_confidence"
                )
                border_targets = sorted(
                    t
                    for t, v in ad_map.items()
                    if v.get("ad_confidence_tier") == "borderline_extrapolation"
                )
                ood_targets = sorted(
                    t for t, v in ad_map.items() if v.get("ad_confidence_tier") == "out_of_domain"
                )
                overall_tier = classify_ad_confidence(
                    max_sim_panel,
                    any(bool(v.get("in_descriptor_box", True)) for v in ad_map.values()),
                    high_confidence_tanimoto=DEFAULT_QSAR_HIGH_CONFIDENCE_TANIMOTO,
                )
                if overall_tier != "high_confidence":
                    model_ad_warnings.append(
                        f"{cmpd.name} has novelty/extrapolation tier '{overall_tier}' across the ChEMBL "
                        f"QSAR panel (nearest training Tanimoto={max_sim_panel:.2f} on {best_target}, < "
                        f"{DEFAULT_QSAR_HIGH_CONFIDENCE_TANIMOTO:.2f}); interpret ML target scores cautiously "
                        "and rely on structural alerts."
                    )
            else:
                best_target = None
                max_sim_panel = 0.0
                high_targets = []
                border_targets = []
                ood_targets = []
                overall_tier = "qsar_disabled"

            admet_pred = admet_by_idx[idx]
            tox = admet_pred.toxicity_endpoints
            has_structural_flag = bool(bioactivation_by_idx[idx] or medchem_alerts_by_idx[idx])
            if (
                tox
                and tox.get("clintox", 1.0) < 0.25
                and (tox.get("ames", 0.0) >= 0.70 or tox.get("sr_are", 0.0) >= 0.55 or has_structural_flag)
            ):
                model_ad_warnings.append(
                    f"{cmpd.name} shows ML toxicity discordance in admet-ai: low ClinTox="
                    f"{tox.get('clintox', 0.0):.2f} / high LD50_Zhu={tox.get('ld50_zhu', 0.0):.2f} despite "
                    f"AMES={tox.get('ames', 0.0):.2f}, SR-ARE={tox.get('sr_are', 0.0):.2f}, and active "
                    "structural alerts (reactive/cytotoxic scaffold outside clinical drug space)."
                )

            model_ad_summaries[idx] = {
                "overall_tier": overall_tier,
                "max_tanimoto_across_panel": round(max_sim_panel, 4),
                "nearest_target": best_target,
                "high_confidence_targets": high_targets,
                "borderline_targets": border_targets,
                "out_of_domain_targets": ood_targets,
            }

        broad_tox_by_idx: dict[int, dict[str, Any]] = {}
        core_adme_by_idx: dict[int, dict[str, Any]] = {}
        for idx, cmpd in enumerate(in_domain_compounds):
            if self.broad_toxicity_registry is not None:
                broad_tox_by_idx[idx] = self.broad_toxicity_registry.predict_compound(cmpd)
            else:
                broad_tox_by_idx[idx] = {"has_broad_toxicity_flag": False, "flags": []}
            if self.core_adme_registry is not None:
                core_adme_by_idx[idx] = self.core_adme_registry.predict_compound(cmpd)
            else:
                core_adme_by_idx[idx] = {}

        compounds_output = [
            {
                **cmpd.to_dict(),
                "stereochemistry": stereochemistry_by_idx[idx],
                "admet": admet_by_idx[idx].to_dict(),
                "ivive_exposure": exposure_by_idx[idx].to_dict(),
                "bioactivation_alerts": [a.to_dict() for a in bioactivation_by_idx[idx]],
                "medicinal_chemistry_alerts": [a.to_dict() for a in medchem_alerts_by_idx[idx]],
                "model_ad_summary": model_ad_summaries[idx],
                "phase2_conjugation": phase2_by_idx[idx].to_dict(),
                "broad_toxicity": broad_tox_by_idx[idx],
                "adme_properties": core_adme_by_idx[idx],
            }
            for idx, cmpd in enumerate(in_domain_compounds)
        ]

        conflict_count = sum(
            1
            for m in mixture_interactions
            if m["type"] in ("biotransformation_conflict", "metabolite_biotransformation_conflict")
        )
        shared_count = sum(
            1
            for m in mixture_interactions
            if m["type"] in ("shared_pathway_accumulation", "metabolite_shared_pathway_accumulation")
        )
        induction_count = sum(
            1
            for m in mixture_interactions
            if m["type"]
            in (
                "metabolic_induction_clearance",
                "bioactivation_induction_synergy",
                "metabolite_bioactivation_induction_synergy",
            )
        )
        metabolite_mixture_count = sum(
            1
            for m in mixture_interactions
            if m["type"]
            in (
                "metabolite_bioactivation_induction_synergy",
                "metabolite_biotransformation_conflict",
                "metabolite_shared_pathway_accumulation",
                "phase2_conjugation_impairment",
            )
        )
        phase2_pathway_count = sum(
            len(p2.matched_rules) for p2 in phase2_by_idx.values()
        )
        bioactivation_count = sum(len(alerts) for alerts in bioactivation_by_idx.values())
        broad_tox_alert_count = sum(
            1 for bt in broad_tox_by_idx.values() if bt.get("has_broad_toxicity_flag")
        )
        ames_pos_count = sum(
            1 for bt in broad_tox_by_idx.values() if bt.get("ames", {}).get("positive")
        )
        ghs_toxic_count = sum(
            1 for bt in broad_tox_by_idx.values() if bt.get("ld50", {}).get("acute_toxic_flag")
        )
        clintox_pos_count = sum(
            1 for bt in broad_tox_by_idx.values() if bt.get("clintox", {}).get("positive")
        )
        if max_organ_score >= 0.50 or broad_tox_alert_count > 0:
            epistemic_status = "high_concern_alert"
        elif max_organ_score >= 0.25 or (bioactivation_count + metabolite_bioactivation_count) > 0:
            epistemic_status = "moderate_panel_signal"
        else:
            epistemic_status = "no_panel_signal_unverified"

        return {
            "engine_version": ENGINE_VERSION,
            "data_status": self.subgraph["_metadata"]["data_status"],
            "admet_backend": self.admet_bridge.backend_name,
            "use_adme_gates": use_adme_gates,
            "use_qsar": effective_use_qsar,
            "simulate_metabolites": effective_simulate_metabolites,
            "simulate_phase2": effective_simulate_phase2,
            "physiological_state": active_state.to_dict(),
            "dosing_applied": any(exp.dose_mg is not None for exp in exposure_by_idx.values()),
            "default_route": default_route_norm,
            "qsar_models_loaded": len(self.qsar_registry.models) if self.qsar_registry else 0,
            "pic50_models_loaded": len(self.pic50_registry.models) if self.pic50_registry else 0,
            "layer_b_endpoints_loaded": len(self.broad_toxicity_registry.models) if self.broad_toxicity_registry else 0,
            "layer_c_endpoints_loaded": len(self.core_adme_registry.models) if self.core_adme_registry else 0,
            "similarity_threshold": self.similarity_threshold,
            "compound_count": len(valid_compounds),
            "in_domain_count": len(in_domain_compounds),
            "is_mixture": len(in_domain_compounds) >= 2,
            "compounds": compounds_output,
            "metabolites": metabolites_output,
            "out_of_domain_compounds": out_of_domain_entries,
            "applicability_domain_warnings": applicability_domain_warnings,
            "model_ad_warnings": model_ad_warnings,
            "stereochemistry_warnings": stereochemistry_warnings,
            "invalid_inputs": invalid_entries,
            "compound_hits": compound_hits,
            "metabolite_hits": metabolite_hits,
            "mixture_interactions": mixture_interactions,
            "organs": organs_output,
            "summary": {
                "physiological_state_id": active_state.state_id,
                "panel_target_count": len(enzymes),
                "highest_risk_organ": highest_organ_id,
                "highest_risk_organ_label": organs_output[highest_organ_id]["label"],
                "max_organ_score": max_organ_score,
                "overall_alert_level": classify_alert(max_organ_score),
                "epistemic_status": epistemic_status,
                "broad_toxicity_alert_count": broad_tox_alert_count,
                "ames_positive_count": ames_pos_count,
                "ghs_acute_toxic_count": ghs_toxic_count,
                "clintox_positive_count": clintox_pos_count,
                "conflict_count": conflict_count,
                "shared_pathway_count": shared_count,
                "induction_interaction_count": induction_count,
                "metabolite_mixture_interaction_count": metabolite_mixture_count,
                "phase2_conjugation_pathway_count": phase2_pathway_count,
                "out_of_domain_count": len(out_of_domain_entries),
                "unassigned_stereocenter_count": sum(
                    1
                    for c in compounds_output
                    if c["stereochemistry"]["has_unassigned_stereocenters"]
                ),
                "bioactivation_alert_count": bioactivation_count,
                "medicinal_chemistry_alert_count": sum(
                    len(alerts) for alerts in medchem_alerts_by_idx.values()
                ),
                "borderline_or_ood_model_count": sum(
                    1
                    for s in model_ad_summaries.values()
                    if s["overall_tier"] in ("borderline_extrapolation", "out_of_domain")
                ),
                "simulated_metabolite_count": len(metabolites_output),
                "metabolite_bioactivation_count": metabolite_bioactivation_count,
                "metabolite_activation_hit_count": metabolite_activation_hit_count,
            },
        }

    def _apply_mixture_rules(
        self,
        *,
        enz: dict[str, Any],
        enz_organs: dict[str, float],
        per_enzyme_hits: dict[int, dict[str, dict[str, Any]]],
        in_domain_compounds: list[StandardizedCompound],
        admet_by_idx: dict[int, AdmetPrediction],
        bioactivation_by_idx: dict[int, list[BioactivationAlert]],
        organs_meta: dict[str, dict[str, Any]],
        organ_contributions: dict[str, list[dict[str, Any]]],
        mixture_interactions: list[dict[str, Any]],
        use_adme_gates: bool,
        active_state: PhysiologicalStateProfile,
        exposure_by_idx: dict[int, IviveExposure] | None = None,
    ) -> None:
        symbol = enz["symbol"]
        role = enz["role"]
        uniprot_id = enz["uniprot_id"]
        affected_organs = sorted(enz_organs.keys())
        clearance_mult = (
            float(active_state.clearance_vulnerability_multipliers.get(symbol, 1.0))
            if role == "biotransformation"
            else 1.0
        )

        if role == "biotransformation":
            inhibitor_idxs = [idx for idx, acts in per_enzyme_hits.items() if "inhibitor" in acts]
            substrate_idxs = [idx for idx, acts in per_enzyme_hits.items() if "substrate" in acts]
            inducer_idxs = [idx for idx, acts in per_enzyme_hits.items() if "inducer" in acts]

            # Rule 1: Inhibitor + substrate biotransformation conflict.
            for inh_idx in inhibitor_idxs:
                for sub_idx in substrate_idxs:
                    if inh_idx == sub_idx:
                        continue
                    inh_hit = per_enzyme_hits[inh_idx]["inhibitor"]
                    sub_hit = per_enzyme_hits[sub_idx]["substrate"]
                    inh_adw = float(inh_hit.get("ad_confidence_weight", 1.0))
                    sub_adw = float(sub_hit.get("ad_confidence_weight", 1.0))
                    if inh_adw < MIN_MIXTURE_AD_CONFIDENCE_WEIGHT or sub_adw < MIN_MIXTURE_AD_CONFIDENCE_WEIGHT:
                        continue
                    pair_adw = math.sqrt(inh_adw * sub_adw)
                    inh_cmpd = in_domain_compounds[inh_idx]
                    sub_cmpd = in_domain_compounds[sub_idx]

                    severity_base = inh_hit["affinity_score"] * sub_hit["affinity_score"] * clearance_mult * pair_adw
                    mixture_interactions.append(
                        {
                            "type": "biotransformation_conflict",
                            "rule": "mixture_biotransformation_conflict",
                            "enzyme": symbol,
                            "uniprot_id": uniprot_id,
                            "inhibitor_compound": inh_cmpd.name,
                            "inhibitor_smiles": inh_cmpd.canonical_smiles,
                            "inhibitor_similarity": round(inh_hit["affinity_score"], 4),
                            "substrate_compound": sub_cmpd.name,
                            "substrate_smiles": sub_cmpd.canonical_smiles,
                            "substrate_similarity": round(sub_hit["affinity_score"], 4),
                            "ad_confidence_weight": round(pair_adw, 4),
                            "affected_organs": affected_organs,
                            "severity_index": round(min(1.0, severity_base * CONFLICT_IMPACT_WEIGHT), 4),
                            "rationale": (
                                f"{inh_cmpd.name} shows {symbol} inhibition affinity while "
                                f"{sub_cmpd.name} matches a {symbol} substrate, elevating metabolic "
                                "clearance conflict risk."
                            ),
                            "data_status": enz.get("data_status", "mock_seed"),
                        }
                    )

                    for organ_id, tissue_weight in enz_organs.items():
                        adme_gate = organs_meta[organ_id]["adme_gate"]
                        if use_adme_gates:
                            inh_adme = self._effective_adme_factor(
                                admet_by_idx[inh_idx], adme_gate, use_adme_gates, active_state
                            )
                            sub_adme = self._effective_adme_factor(
                                admet_by_idx[sub_idx], adme_gate, use_adme_gates, active_state
                            )
                            pair_adme = math.sqrt(inh_adme * sub_adme)
                        else:
                            pair_adme = 1.0
                        organ_mult = float(
                            active_state.organ_risk_multipliers.get((symbol, organ_id), 1.0)
                        )
                        pair_ivive = (
                            math.sqrt(
                                exposure_by_idx[inh_idx].scale_for_organ(organ_id)
                                * exposure_by_idx[sub_idx].scale_for_organ(organ_id)
                            )
                            if exposure_by_idx
                            else 1.0
                        )
                        boost = min(
                            1.0,
                            severity_base
                            * float(tissue_weight)
                            * pair_adme
                            * CONFLICT_IMPACT_WEIGHT
                            * organ_mult
                            * pair_ivive,
                        )
                        organ_contributions[organ_id].append(
                            {
                                "rule": "mixture_biotransformation_conflict",
                                "compounds": [inh_cmpd.name, sub_cmpd.name],
                                "canonical_smiles": [
                                    inh_cmpd.canonical_smiles,
                                    sub_cmpd.canonical_smiles,
                                ],
                                "enzyme": symbol,
                                "uniprot_id": uniprot_id,
                                "enzyme_role": role,
                                "mechanism": "inhibitor_plus_substrate_conflict",
                                "matched_ligand": f"{inh_hit['matched_ligand']} + {sub_hit['matched_ligand']}",
                                "affinity_score": round(severity_base, 4),
                                "action_weight": CONFLICT_IMPACT_WEIGHT,
                                "tissue_weight": round(float(tissue_weight), 4),
                                "adme_gate": adme_gate,
                                "adme_factor": round(pair_adme, 4),
                                "ivive_scale": round(pair_ivive, 4),
                                "ad_confidence_weight": round(pair_adw, 4),
                                "contribution": round(boost, 4),
                                "source_method": "mixture_rule",
                                "data_status": enz.get("data_status", "mock_seed"),
                            }
                        )

            # Rule 2: Inducer + substrate clearance / bioactivation synergy.
            for ind_idx in inducer_idxs:
                for sub_idx in substrate_idxs:
                    if ind_idx == sub_idx:
                        continue
                    ind_hit = per_enzyme_hits[ind_idx]["inducer"]
                    sub_hit = per_enzyme_hits[sub_idx]["substrate"]
                    ind_adw = float(ind_hit.get("ad_confidence_weight", 1.0))
                    sub_adw = float(sub_hit.get("ad_confidence_weight", 1.0))
                    if ind_adw < MIN_MIXTURE_AD_CONFIDENCE_WEIGHT or sub_adw < MIN_MIXTURE_AD_CONFIDENCE_WEIGHT:
                        continue
                    pair_adw = math.sqrt(ind_adw * sub_adw)
                    ind_cmpd = in_domain_compounds[ind_idx]
                    sub_cmpd = in_domain_compounds[sub_idx]

                    matching_alerts = [
                        a for a in bioactivation_by_idx[sub_idx] if symbol in a.primary_enzymes
                    ]
                    severity_base = ind_hit["affinity_score"] * sub_hit["affinity_score"] * pair_adw

                    if matching_alerts:
                        interaction_type = "bioactivation_induction_synergy"
                        rule_name = "mixture_bioactivation_induction_synergy"
                        weight = BIOACTIVATION_SYNERGY_WEIGHT
                        mechanism_label = "inducer_plus_bioactivated_substrate"
                        alert_ids = [a.alert_id for a in matching_alerts]
                        rationale = (
                            f"{ind_cmpd.name} shows {symbol} induction affinity while {sub_cmpd.name} "
                            f"carries {symbol}-mediated bioactivation alert(s) ({', '.join(alert_ids)}), "
                            "amplifying reactive metabolite generation."
                        )
                    else:
                        interaction_type = "metabolic_induction_clearance"
                        rule_name = "mixture_metabolic_induction_clearance"
                        weight = INDUCTION_CLEARANCE_WEIGHT
                        mechanism_label = "inducer_plus_substrate_clearance_shift"
                        alert_ids = []
                        rationale = (
                            f"{ind_cmpd.name} shows {symbol} induction affinity while {sub_cmpd.name} "
                            f"matches a {symbol} substrate, accelerating metabolic clearance."
                        )

                    mixture_interactions.append(
                        {
                            "type": interaction_type,
                            "rule": rule_name,
                            "enzyme": symbol,
                            "uniprot_id": uniprot_id,
                            "inducer_compound": ind_cmpd.name,
                            "inducer_smiles": ind_cmpd.canonical_smiles,
                            "inducer_similarity": round(ind_hit["affinity_score"], 4),
                            "substrate_compound": sub_cmpd.name,
                            "substrate_smiles": sub_cmpd.canonical_smiles,
                            "substrate_similarity": round(sub_hit["affinity_score"], 4),
                            "ad_confidence_weight": round(pair_adw, 4),
                            "bioactivation_alert_ids": alert_ids,
                            "affected_organs": affected_organs,
                            "severity_index": round(min(1.0, severity_base * weight), 4),
                            "rationale": rationale,
                            "data_status": enz.get("data_status", "mock_seed"),
                        }
                    )

                    for organ_id, tissue_weight in enz_organs.items():
                        adme_gate = organs_meta[organ_id]["adme_gate"]
                        if use_adme_gates:
                            ind_adme = self._effective_adme_factor(
                                admet_by_idx[ind_idx], adme_gate, use_adme_gates, active_state
                            )
                            sub_adme = self._effective_adme_factor(
                                admet_by_idx[sub_idx], adme_gate, use_adme_gates, active_state
                            )
                            pair_adme = math.sqrt(ind_adme * sub_adme)
                        else:
                            pair_adme = 1.0
                        organ_mult = float(
                            active_state.organ_risk_multipliers.get((symbol, organ_id), 1.0)
                        )
                        pair_ivive = (
                            math.sqrt(
                                exposure_by_idx[ind_idx].scale_for_organ(organ_id)
                                * exposure_by_idx[sub_idx].scale_for_organ(organ_id)
                            )
                            if exposure_by_idx
                            else 1.0
                        )
                        boost = min(
                            1.0,
                            severity_base * float(tissue_weight) * pair_adme * weight * organ_mult * pair_ivive,
                        )
                        organ_contributions[organ_id].append(
                            {
                                "rule": rule_name,
                                "compounds": [ind_cmpd.name, sub_cmpd.name],
                                "canonical_smiles": [
                                    ind_cmpd.canonical_smiles,
                                    sub_cmpd.canonical_smiles,
                                ],
                                "enzyme": symbol,
                                "uniprot_id": uniprot_id,
                                "enzyme_role": role,
                                "mechanism": mechanism_label,
                                "matched_ligand": f"{ind_hit['matched_ligand']} + {sub_hit['matched_ligand']}",
                                "affinity_score": round(severity_base, 4),
                                "action_weight": weight,
                                "tissue_weight": round(float(tissue_weight), 4),
                                "adme_gate": adme_gate,
                                "adme_factor": round(pair_adme, 4),
                                "ivive_scale": round(pair_ivive, 4),
                                "ad_confidence_weight": round(pair_adw, 4),
                                "contribution": round(boost, 4),
                                "source_method": "mixture_rule",
                                "data_status": enz.get("data_status", "mock_seed"),
                            }
                        )

        # Rule 3: Convergent shared-pathway accumulation across >= 2 distinct compounds.
        active_entries: list[tuple[int, dict[str, Any]]] = []
        for idx, acts in per_enzyme_hits.items():
            cand = None
            if "inhibitor" in acts:
                cand = acts["inhibitor"]
            elif role == "toxicity_target" and "substrate" in acts:
                cand = acts["substrate"]
            if cand is not None and float(cand.get("ad_confidence_weight", 1.0)) >= MIN_MIXTURE_AD_CONFIDENCE_WEIGHT:
                cand_theta = cand.get("max_fractional_occupancy")
                if cand_theta is not None and float(cand_theta) < MIN_MIXTURE_OCCUPANCY_THRESHOLD:
                    continue
                active_entries.append((idx, cand))

        if len(active_entries) >= 2:
            active_entries.sort(key=lambda item: in_domain_compounds[item[0]].canonical_smiles)
            mean_affinity = sum(hit["affinity_score"] for _, hit in active_entries) / len(active_entries)
            ad_conf_mean = sum(float(hit.get("ad_confidence_weight", 1.0)) for _, hit in active_entries) / len(
                active_entries
            )
            names = [in_domain_compounds[idx].name for idx, _ in active_entries]
            smiles_list = [in_domain_compounds[idx].canonical_smiles for idx, _ in active_entries]

            mixture_interactions.append(
                {
                    "type": "shared_pathway_accumulation",
                    "rule": "mixture_shared_pathway_accumulation",
                    "enzyme": symbol,
                    "uniprot_id": uniprot_id,
                    "compounds": names,
                    "canonical_smiles": smiles_list,
                    "mean_affinity": round(mean_affinity, 4),
                    "ad_confidence_weight": round(ad_conf_mean, 4),
                    "affected_organs": affected_organs,
                    "rationale": (
                        f"{len(active_entries)} mixture components converge on {symbol} ({role}), "
                        "accumulating pathway perturbation."
                    ),
                    "data_status": enz.get("data_status", "mock_seed"),
                }
            )

            for organ_id, tissue_weight in enz_organs.items():
                adme_gate = organs_meta[organ_id]["adme_gate"]
                adme_mean = (
                    sum(
                        self._effective_adme_factor(
                            admet_by_idx[idx], adme_gate, use_adme_gates, active_state
                        )
                        for idx, _ in active_entries
                    )
                    / len(active_entries)
                    if use_adme_gates
                    else 1.0
                )
                organ_mult = float(active_state.organ_risk_multipliers.get((symbol, organ_id), 1.0))
                ivive_mean = (
                    sum(exposure_by_idx[idx].scale_for_organ(organ_id) for idx, _ in active_entries)
                    / len(active_entries)
                    if exposure_by_idx
                    else 1.0
                )
                accum = min(
                    1.0,
                    mean_affinity
                    * float(tissue_weight)
                    * adme_mean
                    * CONVERGENT_PATHWAY_WEIGHT
                    * organ_mult
                    * ivive_mean
                    * ad_conf_mean,
                )
                organ_contributions[organ_id].append(
                    {
                        "rule": "mixture_shared_pathway_accumulation",
                        "compounds": names,
                        "canonical_smiles": smiles_list,
                        "enzyme": symbol,
                        "uniprot_id": uniprot_id,
                        "enzyme_role": role,
                        "mechanism": "convergent_pathway_perturbation",
                        "matched_ligand": ", ".join(hit["matched_ligand"] for _, hit in active_entries),
                        "affinity_score": round(mean_affinity, 4),
                        "action_weight": CONVERGENT_PATHWAY_WEIGHT,
                        "tissue_weight": round(float(tissue_weight), 4),
                        "adme_gate": adme_gate,
                        "adme_factor": round(adme_mean, 4),
                        "ivive_scale": round(ivive_mean, 4),
                        "ad_confidence_weight": round(ad_conf_mean, 4),
                        "contribution": round(accum, 4),
                        "source_method": "mixture_rule",
                        "data_status": enz.get("data_status", "mock_seed"),
                    }
                )

    def _apply_metabolite_mixture_rules(
        self,
        *,
        enzymes: list[dict[str, Any]],
        in_domain_compounds: list[StandardizedCompound],
        admet_by_idx: dict[int, AdmetPrediction],
        parent_hits_by_idx: dict[int, dict[str, dict[str, dict[str, Any]]]],
        simulated_records_by_parent: dict[int, list[dict[str, Any]]],
        organs_meta: dict[str, dict[str, Any]],
        organ_contributions: dict[str, list[dict[str, Any]]],
        mixture_interactions: list[dict[str, Any]],
        use_adme_gates: bool,
        effective_simulate_phase2: bool,
        active_state: PhysiologicalStateProfile,
        exposure_by_idx: dict[int, IviveExposure] | None = None,
    ) -> None:
        """Apply cross-compound mixture DDI rules driven by generated Phase I metabolites."""
        enzyme_meta = {enz["symbol"]: enz for enz in enzymes}

        # Rule M1: Inducer parent + bioactivated Phase I metabolite synergy.
        for ind_idx, ind_enz_map in parent_hits_by_idx.items():
            ind_cmpd = in_domain_compounds[ind_idx]
            for symbol, acts in ind_enz_map.items():
                enz = enzyme_meta.get(symbol)
                if enz is None or enz["role"] != "biotransformation" or "inducer" not in acts:
                    continue
                ind_hit = acts["inducer"]
                ind_adw = float(ind_hit.get("ad_confidence_weight", 1.0))
                if ind_adw < MIN_MIXTURE_AD_CONFIDENCE_WEIGHT:
                    continue
                ind_aff = float(ind_hit["affinity_score"])

                for sub_idx, records in simulated_records_by_parent.items():
                    if sub_idx == ind_idx:
                        continue
                    sub_cmpd = in_domain_compounds[sub_idx]
                    for rec in records:
                        met: SimulatedMetabolite = rec["met"]
                        met_admet: AdmetPrediction = rec["met_admet"]
                        met_phase2: Phase2ConjugationProfile = rec["met_phase2"]
                        new_alerts: list[BioactivationAlert] = rec["new_alerts"]
                        if not new_alerts:
                            continue

                        matching_alerts = [
                            a
                            for a in new_alerts
                            if symbol in met.primary_enzymes or symbol in a.primary_enzymes
                        ]
                        if not matching_alerts:
                            continue

                        organ_max_sev: dict[str, float] = {}
                        for alert in matching_alerts:
                            for organ_id, sev in alert.target_organs.items():
                                if organ_id in organs_meta:
                                    organ_max_sev[organ_id] = max(
                                        organ_max_sev.get(organ_id, 0.0), float(sev)
                                    )
                        if not organ_max_sev:
                            continue

                        max_sev = max(organ_max_sev.values())
                        severity_idx = min(
                            1.0,
                            ind_aff
                            * ind_adw
                            * met.formation_probability
                            * max_sev
                            * BIOACTIVATION_SYNERGY_WEIGHT
                            * met_phase2.retention_factor,
                        )
                        alert_ids = [a.alert_id for a in matching_alerts]
                        affected_organs = sorted(organ_max_sev.keys())
                        mixture_interactions.append(
                            {
                                "type": "metabolite_bioactivation_induction_synergy",
                                "rule": "mixture_metabolite_bioactivation_induction_synergy",
                                "enzyme": symbol,
                                "uniprot_id": enz["uniprot_id"],
                                "inducer_compound": ind_cmpd.name,
                                "inducer_smiles": ind_cmpd.canonical_smiles,
                                "inducer_similarity": round(ind_aff, 4),
                                "ad_confidence_weight": round(ind_adw, 4),
                                "substrate_compound": sub_cmpd.name,
                                "substrate_smiles": sub_cmpd.canonical_smiles,
                                "metabolite_name": met.metabolite_name,
                                "metabolite_smiles": met.canonical_smiles,
                                "formation_probability": met.formation_probability,
                                "bioactivation_alert_ids": alert_ids,
                                "affected_organs": affected_organs,
                                "severity_index": round(severity_idx, 4),
                                "rationale": (
                                    f"{ind_cmpd.name} induces {symbol}, accelerating {sub_cmpd.name} "
                                    f"conversion ({met.rule_id}) into reactive {met.canonical_smiles} "
                                    f"({', '.join(alert_ids)})."
                                ),
                                "data_status": met.data_status,
                            }
                        )

                        for organ_id, sev in organ_max_sev.items():
                            adme_gate = organs_meta[organ_id]["adme_gate"]
                            if use_adme_gates:
                                pair_adme = math.sqrt(
                                    self._effective_adme_factor(
                                        admet_by_idx[ind_idx], adme_gate, use_adme_gates, active_state
                                    )
                                    * self._effective_adme_factor(
                                        met_admet, adme_gate, use_adme_gates, active_state
                                    )
                                )
                            else:
                                pair_adme = 1.0
                            pair_ivive = (
                                math.sqrt(
                                    exposure_by_idx[ind_idx].scale_for_organ(organ_id)
                                    * exposure_by_idx[sub_idx].scale_for_organ(organ_id)
                                )
                                if exposure_by_idx
                                else 1.0
                            )
                            dili_mult = (
                                exposure_by_idx[sub_idx].dili_dose_burden_multiplier
                                if exposure_by_idx and organ_id == "organ-liver"
                                else 1.0
                            )
                            boost = min(
                                1.0,
                                ind_aff
                                * ind_adw
                                * met.formation_probability
                                * sev
                                * BIOACTIVATION_SYNERGY_WEIGHT
                                * pair_adme
                                * met_phase2.retention_factor
                                * pair_ivive
                                * dili_mult,
                            )
                            organ_contributions[organ_id].append(
                                {
                                    "rule": "mixture_metabolite_bioactivation_induction_synergy",
                                    "compounds": [ind_cmpd.name, f"{sub_cmpd.name} -> {met.rule_id}"],
                                    "canonical_smiles": sorted(
                                        [ind_cmpd.canonical_smiles, met.canonical_smiles]
                                    ),
                                    "enzyme": symbol,
                                    "uniprot_id": enz["uniprot_id"],
                                    "enzyme_role": "bioactivation",
                                    "mechanism": "inducer_plus_phase1_metabolite_bioactivation",
                                    "matched_ligand": f"{ind_hit['matched_ligand']} + {', '.join(alert_ids)}",
                                    "affinity_score": round(ind_aff * sev, 4),
                                    "action_weight": round(
                                        met.formation_probability * BIOACTIVATION_SYNERGY_WEIGHT, 4
                                    ),
                                    "phase2_retention_factor": round(met_phase2.retention_factor, 4),
                                    "tissue_weight": 1.0,
                                    "adme_gate": adme_gate,
                                    "adme_factor": round(pair_adme, 4),
                                    "ivive_scale": round(pair_ivive * dili_mult, 4),
                                    "ad_confidence_weight": round(ind_adw, 4),
                                    "contribution": round(boost, 4),
                                    "source_method": "metabolite_mixture_rule",
                                    "data_status": met.data_status,
                                }
                            )

        # Rule M2: Metabolite-mediated biotransformation conflict (inhibitor + substrate across distinct parents).
        for parent_idx, records in simulated_records_by_parent.items():
            parent_cmpd = in_domain_compounds[parent_idx]
            for rec in records:
                met = rec["met"]
                met_admet = rec["met_admet"]
                for (symbol, met_action), hit_info in rec["novel_or_gained_hits"].items():
                    enz = enzyme_meta.get(symbol)
                    if enz is None or enz["role"] != "biotransformation":
                        continue
                    if met_action not in ("inhibitor", "substrate"):
                        continue

                    partner_action = "substrate" if met_action == "inhibitor" else "inhibitor"
                    met_aff = float(hit_info["hit"]["affinity_score"])
                    met_adw = float(hit_info["hit"].get("ad_confidence_weight", 1.0))
                    if met_adw < MIN_MIXTURE_AD_CONFIDENCE_WEIGHT:
                        continue
                    enz_organs: dict[str, float] = effective_enzyme_organs(
                        symbol, enz["organs"], active_state
                    )
                    affected_organs = sorted(enz_organs.keys())
                    clearance_mult = float(
                        active_state.clearance_vulnerability_multipliers.get(symbol, 1.0)
                    )

                    for other_idx, other_enz_map in parent_hits_by_idx.items():
                        if other_idx == parent_idx:
                            continue
                        partner_hit = other_enz_map.get(symbol, {}).get(partner_action)
                        if partner_hit is None:
                            continue
                        other_adw = float(partner_hit.get("ad_confidence_weight", 1.0))
                        if other_adw < MIN_MIXTURE_AD_CONFIDENCE_WEIGHT:
                            continue
                        pair_adw = math.sqrt(met_adw * other_adw)
                        other_cmpd = in_domain_compounds[other_idx]
                        other_aff = float(partner_hit["affinity_score"])
                        severity_base = (
                            met_aff
                            * other_aff
                            * met.formation_probability
                            * METABOLITE_MIXTURE_WEIGHT
                            * clearance_mult
                            * pair_adw
                        )

                        if met_action == "inhibitor":
                            inh_name, inh_smi, inh_aff = met.metabolite_name, met.canonical_smiles, met_aff
                            sub_name, sub_smi, sub_aff = other_cmpd.name, other_cmpd.canonical_smiles, other_aff
                        else:
                            inh_name, inh_smi, inh_aff = other_cmpd.name, other_cmpd.canonical_smiles, other_aff
                            sub_name, sub_smi, sub_aff = met.metabolite_name, met.canonical_smiles, met_aff

                        mixture_interactions.append(
                            {
                                "type": "metabolite_biotransformation_conflict",
                                "rule": "mixture_metabolite_biotransformation_conflict",
                                "enzyme": symbol,
                                "uniprot_id": enz["uniprot_id"],
                                "parent_compound": parent_cmpd.name,
                                "metabolite_name": met.metabolite_name,
                                "metabolite_smiles": met.canonical_smiles,
                                "formation_probability": met.formation_probability,
                                "inhibitor_compound": inh_name,
                                "inhibitor_smiles": inh_smi,
                                "inhibitor_similarity": round(inh_aff, 4),
                                "substrate_compound": sub_name,
                                "substrate_smiles": sub_smi,
                                "substrate_similarity": round(sub_aff, 4),
                                "ad_confidence_weight": round(pair_adw, 4),
                                "affected_organs": affected_organs,
                                "severity_index": round(min(1.0, severity_base * CONFLICT_IMPACT_WEIGHT), 4),
                                "rationale": (
                                    f"Phase I metabolite {met.metabolite_name} ({met_action} on {symbol}) "
                                    f"conflicts with {other_cmpd.name} ({partner_action})."
                                ),
                                "data_status": met.data_status,
                            }
                        )

                        for organ_id, tissue_weight in enz_organs.items():
                            adme_gate = organs_meta[organ_id]["adme_gate"]
                            if use_adme_gates:
                                pair_adme = math.sqrt(
                                    self._effective_adme_factor(
                                        met_admet, adme_gate, use_adme_gates, active_state
                                    )
                                    * self._effective_adme_factor(
                                        admet_by_idx[other_idx], adme_gate, use_adme_gates, active_state
                                    )
                                )
                            else:
                                pair_adme = 1.0
                            organ_mult = float(
                                active_state.organ_risk_multipliers.get((symbol, organ_id), 1.0)
                            )
                            pair_ivive = (
                                math.sqrt(
                                    exposure_by_idx[parent_idx].scale_for_organ(organ_id)
                                    * exposure_by_idx[other_idx].scale_for_organ(organ_id)
                                )
                                if exposure_by_idx
                                else 1.0
                            )
                            boost = min(
                                1.0,
                                severity_base
                                * float(tissue_weight)
                                * pair_adme
                                * CONFLICT_IMPACT_WEIGHT
                                * organ_mult
                                * pair_ivive,
                            )
                            organ_contributions[organ_id].append(
                                {
                                    "rule": "mixture_metabolite_biotransformation_conflict",
                                    "compounds": [f"{parent_cmpd.name} -> {met.rule_id}", other_cmpd.name],
                                    "canonical_smiles": sorted([met.canonical_smiles, other_cmpd.canonical_smiles]),
                                    "enzyme": symbol,
                                    "uniprot_id": enz["uniprot_id"],
                                    "enzyme_role": enz["role"],
                                    "mechanism": "metabolite_inhibitor_plus_substrate_conflict",
                                    "matched_ligand": f"{hit_info['hit']['matched_ligand']} + {partner_hit['matched_ligand']}",
                                    "affinity_score": round(met_aff * other_aff, 4),
                                    "action_weight": round(
                                        met.formation_probability * METABOLITE_MIXTURE_WEIGHT * CONFLICT_IMPACT_WEIGHT,
                                        4,
                                    ),
                                    "tissue_weight": round(float(tissue_weight), 4),
                                    "adme_gate": adme_gate,
                                    "adme_factor": round(pair_adme, 4),
                                    "ivive_scale": round(pair_ivive, 4),
                                    "ad_confidence_weight": round(pair_adw, 4),
                                    "contribution": round(boost, 4),
                                    "source_method": "metabolite_mixture_rule",
                                    "data_status": met.data_status,
                                }
                            )

        # Rule M3: Metabolite shared-pathway accumulation on toxicity targets.
        for parent_idx, records in simulated_records_by_parent.items():
            parent_cmpd = in_domain_compounds[parent_idx]
            for rec in records:
                met = rec["met"]
                met_admet = rec["met_admet"]
                for (symbol, met_action), hit_info in rec["novel_or_gained_hits"].items():
                    enz = enzyme_meta.get(symbol)
                    if enz is None or enz["role"] != "toxicity_target":
                        continue
                    if met_action not in ("inhibitor", "substrate"):
                        continue

                    met_aff = float(hit_info["hit"]["affinity_score"])
                    met_adw = float(hit_info["hit"].get("ad_confidence_weight", 1.0))
                    if met_adw < MIN_MIXTURE_AD_CONFIDENCE_WEIGHT:
                        continue
                    met_theta_max = hit_info["hit"].get("max_fractional_occupancy")
                    if met_theta_max is not None and float(met_theta_max) < MIN_MIXTURE_OCCUPANCY_THRESHOLD:
                        continue
                    enz_organs = effective_enzyme_organs(symbol, enz["organs"], active_state)
                    affected_organs = sorted(enz_organs.keys())

                    for other_idx, other_enz_map in parent_hits_by_idx.items():
                        if other_idx == parent_idx:
                            continue
                        other_acts = other_enz_map.get(symbol, {})
                        other_hit = other_acts.get("inhibitor") or other_acts.get("substrate")
                        if other_hit is None:
                            continue
                        other_adw = float(other_hit.get("ad_confidence_weight", 1.0))
                        if other_adw < MIN_MIXTURE_AD_CONFIDENCE_WEIGHT:
                            continue
                        other_theta_max = other_hit.get("max_fractional_occupancy")
                        if other_theta_max is not None and float(other_theta_max) < MIN_MIXTURE_OCCUPANCY_THRESHOLD:
                            continue
                        pair_adw = math.sqrt(met_adw * other_adw)
                        other_cmpd = in_domain_compounds[other_idx]
                        other_aff = float(other_hit["affinity_score"])
                        mean_aff = 0.5 * (met_aff + other_aff)
                        pair_smiles = sorted([met.canonical_smiles, other_cmpd.canonical_smiles])
                        pair_names = [
                            name
                            for _, name in sorted(
                                [
                                    (met.canonical_smiles, f"{parent_cmpd.name} -> {met.rule_id}"),
                                    (other_cmpd.canonical_smiles, other_cmpd.name),
                                ]
                            )
                        ]

                        mixture_interactions.append(
                            {
                                "type": "metabolite_shared_pathway_accumulation",
                                "rule": "mixture_metabolite_shared_pathway_accumulation",
                                "enzyme": symbol,
                                "uniprot_id": enz["uniprot_id"],
                                "parent_compound": parent_cmpd.name,
                                "metabolite_name": met.metabolite_name,
                                "metabolite_smiles": met.canonical_smiles,
                                "formation_probability": met.formation_probability,
                                "compounds": pair_names,
                                "canonical_smiles": pair_smiles,
                                "mean_affinity": round(mean_aff, 4),
                                "ad_confidence_weight": round(pair_adw, 4),
                                "affected_organs": affected_organs,
                                "rationale": (
                                    f"Phase I metabolite {met.metabolite_name} converges with "
                                    f"{other_cmpd.name} on {symbol} ({enz['role']})."
                                ),
                                "data_status": met.data_status,
                            }
                        )

                        for organ_id, tissue_weight in enz_organs.items():
                            adme_gate = organs_meta[organ_id]["adme_gate"]
                            if use_adme_gates:
                                adme_mean = 0.5 * (
                                    self._effective_adme_factor(
                                        met_admet, adme_gate, use_adme_gates, active_state
                                    )
                                    + self._effective_adme_factor(
                                        admet_by_idx[other_idx], adme_gate, use_adme_gates, active_state
                                    )
                                )
                            else:
                                adme_mean = 1.0
                            eff_weight = (
                                met.formation_probability
                                * METABOLITE_MIXTURE_WEIGHT
                                * CONVERGENT_PATHWAY_WEIGHT
                            )
                            organ_mult = float(
                                active_state.organ_risk_multipliers.get((symbol, organ_id), 1.0)
                            )
                            ivive_mean = (
                                0.5
                                * (
                                    exposure_by_idx[parent_idx].scale_for_organ(organ_id)
                                    + exposure_by_idx[other_idx].scale_for_organ(organ_id)
                                )
                                if exposure_by_idx
                                else 1.0
                            )
                            accum = min(
                                1.0,
                                mean_aff
                                * float(tissue_weight)
                                * adme_mean
                                * eff_weight
                                * organ_mult
                                * ivive_mean
                                * pair_adw,
                            )
                            organ_contributions[organ_id].append(
                                {
                                    "rule": "mixture_metabolite_shared_pathway_accumulation",
                                    "compounds": pair_names,
                                    "canonical_smiles": pair_smiles,
                                    "enzyme": symbol,
                                    "uniprot_id": enz["uniprot_id"],
                                    "enzyme_role": enz["role"],
                                    "mechanism": "metabolite_convergent_pathway_perturbation",
                                    "matched_ligand": f"{hit_info['hit']['matched_ligand']}, {other_hit['matched_ligand']}",
                                    "affinity_score": round(mean_aff, 4),
                                    "action_weight": round(eff_weight, 4),
                                    "tissue_weight": round(float(tissue_weight), 4),
                                    "adme_gate": adme_gate,
                                    "adme_factor": round(adme_mean, 4),
                                    "ivive_scale": round(ivive_mean, 4),
                                    "ad_confidence_weight": round(pair_adw, 4),
                                    "contribution": round(accum, 4),
                                    "source_method": "metabolite_mixture_rule",
                                    "data_status": met.data_status,
                                }
                            )

        # Rule M4: Phase II UGT1A1 impairment on bioactivated Phase I metabolites.
        if effective_simulate_phase2:
            seen_impairment: set[tuple[int, int, str]] = set()
            for parent_idx, records in simulated_records_by_parent.items():
                parent_cmpd = in_domain_compounds[parent_idx]
                for rec in records:
                    met = rec["met"]
                    met_admet = rec["met_admet"]
                    met_phase2 = rec["met_phase2"]
                    new_alerts = rec["new_alerts"]
                    if not new_alerts or not met_phase2.impaired_enzymes:
                        continue

                    for enz_sym in met_phase2.impaired_enzymes:
                        inh_pair = rec["inhibited_sources"].get(enz_sym)
                        if inh_pair is None:
                            continue
                        inh_idx, inh_aff = inh_pair
                        dedup_key = (inh_idx, parent_idx, met.canonical_smiles)
                        if dedup_key in seen_impairment:
                            continue
                        seen_impairment.add(dedup_key)

                        inh_cmpd = in_domain_compounds[inh_idx]
                        alert_ids = [a.alert_id for a in new_alerts]
                        hepatic_adme = (
                            math.sqrt(
                                self._effective_adme_factor(
                                    admet_by_idx[inh_idx], "hepatic_access", use_adme_gates, active_state
                                )
                                * self._effective_adme_factor(
                                    met_admet, "hepatic_access", use_adme_gates, active_state
                                )
                            )
                            if use_adme_gates
                            else 1.0
                        )
                        pair_hepatic_ivive = (
                            math.sqrt(
                                exposure_by_idx[inh_idx].scale_for_organ("organ-liver")
                                * exposure_by_idx[parent_idx].scale_for_organ("organ-liver")
                            )
                            if exposure_by_idx
                            else 1.0
                        )
                        impair_score = min(
                            1.0,
                            inh_aff
                            * met.formation_probability
                            * PHASE2_IMPAIRMENT_WEIGHT
                            * hepatic_adme
                            * pair_hepatic_ivive,
                        )
                        mixture_interactions.append(
                            {
                                "type": "phase2_conjugation_impairment",
                                "rule": "mixture_phase2_conjugation_impairment",
                                "enzyme": enz_sym,
                                "uniprot_id": "P22309" if enz_sym == "UGT1A1" else "N/A",
                                "inhibitor_compound": inh_cmpd.name,
                                "inhibitor_smiles": inh_cmpd.canonical_smiles,
                                "inhibitor_similarity": round(inh_aff, 4),
                                "substrate_compound": parent_cmpd.name,
                                "substrate_smiles": parent_cmpd.canonical_smiles,
                                "metabolite_name": met.metabolite_name,
                                "metabolite_smiles": met.canonical_smiles,
                                "formation_probability": met.formation_probability,
                                "bioactivation_alert_ids": alert_ids,
                                "affected_organs": ["organ-liver"],
                                "severity_index": round(impair_score, 4),
                                "rationale": (
                                    f"{inh_cmpd.name} inhibits {enz_sym}, impairing Phase II conjugation "
                                    f"of Phase I metabolite {met.metabolite_name} ({', '.join(alert_ids)})."
                                ),
                                "data_status": "literature_phase2_smarts",
                            }
                        )
                        organ_contributions["organ-liver"].append(
                            {
                                "rule": "mixture_phase2_conjugation_impairment",
                                "compounds": [inh_cmpd.name, f"{parent_cmpd.name} -> {met.rule_id}"],
                                "canonical_smiles": sorted([inh_cmpd.canonical_smiles, met.canonical_smiles]),
                                "enzyme": enz_sym,
                                "uniprot_id": "P22309" if enz_sym == "UGT1A1" else "N/A",
                                "enzyme_role": "phase2_conjugation",
                                "mechanism": "phase2_metabolite_detoxification_impairment",
                                "matched_ligand": f"{enz_sym} + {', '.join(alert_ids)}",
                                "affinity_score": round(inh_aff, 4),
                                "action_weight": round(
                                    met.formation_probability * PHASE2_IMPAIRMENT_WEIGHT, 4
                                ),
                                "tissue_weight": 1.0,
                                "adme_gate": "hepatic_access",
                                "adme_factor": round(hepatic_adme, 4),
                                "ivive_scale": round(pair_hepatic_ivive, 4),
                                "contribution": round(impair_score, 4),
                                "source_method": "phase2_impairment_rule",
                                "data_status": "literature_phase2_smarts",
                            }
                        )
