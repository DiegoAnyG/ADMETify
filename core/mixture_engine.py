"""Deterministic, auditable rule engine for single-compound and mixture organ risk."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

from core.admet_bridge import AdmetBridge, AdmetPrediction
from core.chemistry import (
    InvalidSmilesError,
    StandardizedCompound,
    match_reference_ligands,
    standardize_batch,
)

ENGINE_VERSION = "0.1.0"
DEFAULT_SUBGRAPH_PATH = Path(__file__).resolve().parent.parent / "data" / "enzymes_subgraph.json"
DEFAULT_SIMILARITY_THRESHOLD = 0.25

# Weighting constants kept explicit for auditability.
SUBSTRATE_BASELINE_WEIGHT = 0.35
CONFLICT_IMPACT_WEIGHT = 0.65
CONVERGENT_PATHWAY_WEIGHT = 0.20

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
    ) -> None:
        if not (0.0 <= similarity_threshold <= 1.0):
            raise ValueError("similarity_threshold must be between 0.0 and 1.0.")
        self.subgraph = subgraph if subgraph is not None else load_subgraph()
        self.admet_bridge = admet_bridge if admet_bridge is not None else AdmetBridge()
        self.similarity_threshold = similarity_threshold

    def evaluate(
        self,
        inputs: Iterable[str | tuple[str, str] | dict[str, Any]],
        strict: bool = False,
    ) -> dict[str, Any]:
        """Evaluate one or more SMILES inputs across all enzymes and target organs."""
        raw_list = list(inputs)
        valid_compounds, invalid_entries = standardize_batch(raw_list)
        if strict and invalid_entries:
            raise InvalidSmilesError(invalid_entries[0]["error"])

        admet_by_idx: dict[int, AdmetPrediction] = {
            idx: self.admet_bridge.predict(cmpd) for idx, cmpd in enumerate(valid_compounds)
        }

        organs_meta: dict[str, dict[str, Any]] = self.subgraph["organs"]
        enzymes: list[dict[str, Any]] = self.subgraph["enzymes"]

        organ_contributions: dict[str, list[dict[str, Any]]] = {oid: [] for oid in organs_meta}
        mixture_interactions: list[dict[str, Any]] = []
        compound_hits: list[dict[str, Any]] = []

        for enz in enzymes:
            symbol = enz["symbol"]
            role = enz["role"]
            uniprot_id = enz["uniprot_id"]
            enz_organs: dict[str, float] = enz["organs"]
            ref_ligands: list[dict[str, Any]] = enz.get("reference_ligands", [])

            # Track best hit per (compound_idx, action) so multiple seed ligands
            # for the same mechanism do not artificially double-count one compound.
            per_enzyme_hits: dict[int, dict[str, dict[str, Any]]] = {}

            for idx, cmpd in enumerate(valid_compounds):
                admet = admet_by_idx[idx]
                matches = match_reference_ligands(
                    cmpd,
                    ref_ligands,
                    threshold=self.similarity_threshold,
                )
                best_by_action: dict[str, dict[str, Any]] = {}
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
                        }

                # Optional ML CYP inhibition signal from admet-ai when available.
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
                        }
                    elif ml_cyp_prob > existing_inh["affinity_score"]:
                        existing_inh["affinity_score"] = float(ml_cyp_prob)
                        existing_inh["source_method"] = "ecfp4_tanimoto+admet_ai"

                if best_by_action:
                    per_enzyme_hits[idx] = best_by_action

                for action, hit in sorted(best_by_action.items()):
                    action_weight = (
                        SUBSTRATE_BASELINE_WEIGHT
                        if role == "biotransformation" and action == "substrate"
                        else 1.0
                    )
                    compound_hits.append(
                        {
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
                        }
                    )
                    for organ_id, tissue_weight in enz_organs.items():
                        adme_gate = organs_meta[organ_id]["adme_gate"]
                        adme_factor = float(admet.access_factors[adme_gate])
                        score = hit["affinity_score"] * action_weight * float(tissue_weight) * adme_factor
                        organ_contributions[organ_id].append(
                            {
                                "rule": "single_compound_enzyme_perturbation",
                                "compounds": [cmpd.name],
                                "canonical_smiles": [cmpd.canonical_smiles],
                                "enzyme": symbol,
                                "uniprot_id": uniprot_id,
                                "enzyme_role": role,
                                "mechanism": action,
                                "matched_ligand": hit["matched_ligand"],
                                "affinity_score": round(hit["affinity_score"], 4),
                                "action_weight": action_weight,
                                "tissue_weight": round(float(tissue_weight), 4),
                                "adme_gate": adme_gate,
                                "adme_factor": round(adme_factor, 4),
                                "contribution": round(min(1.0, score), 4),
                                "source_method": hit["source_method"],
                                "data_status": hit["data_status"],
                            }
                        )

            if len(valid_compounds) >= 2 and len(per_enzyme_hits) >= 2:
                self._apply_mixture_rules(
                    enz=enz,
                    per_enzyme_hits=per_enzyme_hits,
                    valid_compounds=valid_compounds,
                    admet_by_idx=admet_by_idx,
                    organs_meta=organs_meta,
                    organ_contributions=organ_contributions,
                    mixture_interactions=mixture_interactions,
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
            organ_score = combine_risks([c["contribution"] for c in contribs])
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
                str(item.get("inhibitor_smiles", "")),
                str(item.get("substrate_smiles", "")),
            )
        )
        compound_hits.sort(
            key=lambda item: (-item["affinity_score"], item["enzyme"], item["canonical_smiles"], item["action"])
        )

        highest_organ_id = max(
            organs_output.keys(),
            key=lambda oid: (organs_output[oid]["score"], oid),
        )
        max_organ_score = organs_output[highest_organ_id]["score"]

        compounds_output = [
            {
                **cmpd.to_dict(),
                "admet": admet_by_idx[idx].to_dict(),
            }
            for idx, cmpd in enumerate(valid_compounds)
        ]

        conflict_count = sum(1 for m in mixture_interactions if m["type"] == "biotransformation_conflict")
        shared_count = sum(1 for m in mixture_interactions if m["type"] == "shared_pathway_accumulation")

        return {
            "engine_version": ENGINE_VERSION,
            "data_status": self.subgraph["_metadata"]["data_status"],
            "admet_backend": self.admet_bridge.backend_name,
            "similarity_threshold": self.similarity_threshold,
            "compound_count": len(valid_compounds),
            "is_mixture": len(valid_compounds) >= 2,
            "compounds": compounds_output,
            "invalid_inputs": invalid_entries,
            "compound_hits": compound_hits,
            "mixture_interactions": mixture_interactions,
            "organs": organs_output,
            "summary": {
                "highest_risk_organ": highest_organ_id,
                "highest_risk_organ_label": organs_output[highest_organ_id]["label"],
                "max_organ_score": max_organ_score,
                "overall_alert_level": classify_alert(max_organ_score),
                "conflict_count": conflict_count,
                "shared_pathway_count": shared_count,
            },
        }

    def _apply_mixture_rules(
        self,
        *,
        enz: dict[str, Any],
        per_enzyme_hits: dict[int, dict[str, dict[str, Any]]],
        valid_compounds: list[StandardizedCompound],
        admet_by_idx: dict[int, AdmetPrediction],
        organs_meta: dict[str, dict[str, Any]],
        organ_contributions: dict[str, list[dict[str, Any]]],
        mixture_interactions: list[dict[str, Any]],
    ) -> None:
        symbol = enz["symbol"]
        role = enz["role"]
        uniprot_id = enz["uniprot_id"]
        enz_organs: dict[str, float] = enz["organs"]
        affected_organs = sorted(enz_organs.keys())

        # Rule 1: Biotransformation inhibitor + substrate conflict across distinct compounds.
        if role == "biotransformation":
            inhibitor_idxs = [idx for idx, acts in per_enzyme_hits.items() if "inhibitor" in acts]
            substrate_idxs = [idx for idx, acts in per_enzyme_hits.items() if "substrate" in acts]

            for inh_idx in inhibitor_idxs:
                for sub_idx in substrate_idxs:
                    if inh_idx == sub_idx:
                        continue
                    inh_hit = per_enzyme_hits[inh_idx]["inhibitor"]
                    sub_hit = per_enzyme_hits[sub_idx]["substrate"]
                    inh_cmpd = valid_compounds[inh_idx]
                    sub_cmpd = valid_compounds[sub_idx]

                    severity_base = inh_hit["affinity_score"] * sub_hit["affinity_score"]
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
                        inh_adme = admet_by_idx[inh_idx].access_factors[adme_gate]
                        sub_adme = admet_by_idx[sub_idx].access_factors[adme_gate]
                        pair_adme = math.sqrt(inh_adme * sub_adme)
                        boost = min(
                            1.0,
                            severity_base * float(tissue_weight) * pair_adme * CONFLICT_IMPACT_WEIGHT,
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
                                "contribution": round(boost, 4),
                                "source_method": "mixture_rule",
                                "data_status": enz.get("data_status", "mock_seed"),
                            }
                        )

        # Rule 2: Convergent shared-pathway accumulation across >= 2 distinct compounds.
        active_entries: list[tuple[int, dict[str, Any]]] = []
        for idx, acts in per_enzyme_hits.items():
            # Prioritize non-substrate actions; include substrate only on toxicity targets.
            if "inhibitor" in acts:
                active_entries.append((idx, acts["inhibitor"]))
            elif role == "toxicity_target" and "substrate" in acts:
                active_entries.append((idx, acts["substrate"]))

        if len(active_entries) >= 2:
            active_entries.sort(key=lambda item: valid_compounds[item[0]].canonical_smiles)
            mean_affinity = sum(hit["affinity_score"] for _, hit in active_entries) / len(active_entries)
            names = [valid_compounds[idx].name for idx, _ in active_entries]
            smiles_list = [valid_compounds[idx].canonical_smiles for idx, _ in active_entries]

            mixture_interactions.append(
                {
                    "type": "shared_pathway_accumulation",
                    "rule": "mixture_shared_pathway_accumulation",
                    "enzyme": symbol,
                    "uniprot_id": uniprot_id,
                    "compounds": names,
                    "canonical_smiles": smiles_list,
                    "mean_affinity": round(mean_affinity, 4),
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
                adme_mean = sum(
                    admet_by_idx[idx].access_factors[adme_gate] for idx, _ in active_entries
                ) / len(active_entries)
                accum = min(
                    1.0,
                    mean_affinity * float(tissue_weight) * adme_mean * CONVERGENT_PATHWAY_WEIGHT,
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
                        "contribution": round(accum, 4),
                        "source_method": "mixture_rule",
                        "data_status": enz.get("data_status", "mock_seed"),
                    }
                )
