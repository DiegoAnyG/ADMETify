"""Literature-curated physiological and pathological organ-state modifiers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PhysiologicalStateProfile:
    """Auditable modifier profile representing basal or pathological organ physiology."""

    state_id: str
    label: str
    description: str
    organ_weight_floors: dict[str, dict[str, float]]
    organ_risk_multipliers: dict[tuple[str, str], float]
    clearance_vulnerability_multipliers: dict[str, float]
    phase2_capacity_scale: float
    adme_gate_multipliers: dict[str, float]
    literature_references: tuple[str, ...]
    data_status: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of this physiological state."""
        return {
            "state_id": self.state_id,
            "label": self.label,
            "description": self.description,
            "organ_weight_floors": {
                sym: dict(organs) for sym, organs in self.organ_weight_floors.items()
            },
            "organ_risk_multipliers": {
                f"{sym}:{oid}": mult
                for (sym, oid), mult in sorted(self.organ_risk_multipliers.items())
            },
            "clearance_vulnerability_multipliers": dict(self.clearance_vulnerability_multipliers),
            "phase2_capacity_scale": self.phase2_capacity_scale,
            "adme_gate_multipliers": dict(self.adme_gate_multipliers),
            "literature_references": list(self.literature_references),
            "data_status": self.data_status,
        }


PHYSIOLOGICAL_STATES: dict[str, PhysiologicalStateProfile] = {
    "healthy_basal": PhysiologicalStateProfile(
        state_id="healthy_basal",
        label="Healthy Basal (HPA + GTEx Baseline)",
        description=(
            "Unmodified normal adult organ expression from Human Protein Atlas IHC and "
            "GTEx median RNA-seq TPM."
        ),
        organ_weight_floors={},
        organ_risk_multipliers={},
        clearance_vulnerability_multipliers={},
        phase2_capacity_scale=1.0,
        adme_gate_multipliers={},
        literature_references=(
            "The Human Protein Atlas normal tissue IHC",
            "GTEx Portal normal tissue median TPM",
        ),
        data_status="hpa_gtex_basal",
    ),
    "acute_inflammation": PhysiologicalStateProfile(
        state_id="acute_inflammation",
        label="Acute Inflammation (COX-2 Induction & CYP Phenoconversion)",
        description=(
            "Models cytokine-driven COX-2 upregulation in renal/cardiovascular/GI/pulmonary "
            "tissues paired with inflammatory CYP suppression (phenoconversion) and mild Phase II reduction."
        ),
        organ_weight_floors={
            "COX-2": {
                "organ-kidney": 0.90,
                "organ-heart": 0.85,
                "organ-gi": 0.85,
                "organ-lungs": 0.65,
            }
        },
        organ_risk_multipliers={},
        clearance_vulnerability_multipliers={
            "CYP3A4": 1.25,
            "CYP1A2": 1.25,
            "CYP2C9": 1.25,
            "CYP2C19": 1.25,
        },
        phase2_capacity_scale=0.85,
        adme_gate_multipliers={},
        literature_references=(
            "Seibert et al. (1994) PNAS",
            "Warner & Mitchell (2004) FASEB J.",
            "Morgan et al. (2008) Clin. Pharmacol. Ther.",
            "Shah & Smith (2015) Br. J. Clin. Pharmacol.",
        ),
        data_status="literature_pathophysiology_modifier",
    ),
    "hepatic_impairment": PhysiologicalStateProfile(
        state_id="hepatic_impairment",
        label="Hepatic Impairment / GSH Depletion (Child-Pugh B/C)",
        description=(
            "Models reduced hepatic CYP clearance, depleted Phase II/GSH detoxification reserve "
            "(45% capacity), and heightened BSEP cholestatic vulnerability."
        ),
        organ_weight_floors={},
        organ_risk_multipliers={
            ("BSEP", "organ-liver"): 1.25,
        },
        clearance_vulnerability_multipliers={
            "CYP3A4": 1.35,
            "CYP2D6": 1.35,
            "CYP2C9": 1.35,
            "CYP1A2": 1.35,
            "CYP2C19": 1.35,
            "CYP2E1": 1.35,
        },
        phase2_capacity_scale=0.45,
        adme_gate_multipliers={
            "systemic_access": 1.15,
        },
        literature_references=(
            "Verbeeck (2008) Eur. J. Clin. Pharmacol.",
            "Edginton & Willmann (2008) Clin. Pharmacokinet.",
            "Kaplowitz (2005) Nat. Rev. Drug Discov.",
        ),
        data_status="literature_pathophysiology_modifier",
    ),
    "renal_impairment": PhysiologicalStateProfile(
        state_id="renal_impairment",
        label="Renal Impairment / CKD Vulnerability",
        description=(
            "Models heightened nephrotoxicity sensitivity to prostaglandin/ACE perturbation "
            "(COX-1, COX-2, ACE) alongside uremic systemic retention and mild CYP suppression."
        ),
        organ_weight_floors={},
        organ_risk_multipliers={
            ("COX-1", "organ-kidney"): 1.30,
            ("COX-2", "organ-kidney"): 1.30,
            ("ACE", "organ-kidney"): 1.30,
        },
        clearance_vulnerability_multipliers={
            "CYP3A4": 1.15,
            "CYP2D6": 1.15,
        },
        phase2_capacity_scale=0.90,
        adme_gate_multipliers={
            "renal_access": 1.25,
            "systemic_access": 1.15,
        },
        literature_references=(
            "Nolin et al. (2008) Clin. Pharmacol. Ther.",
            "FDA Guidance: Pharmacokinetics in Patients with Impaired Renal Function (2024)",
        ),
        data_status="literature_pathophysiology_modifier",
    ),
}

# Clinical hazard organ relevance scaling (ICH S7B 2005 / Redfern et al. 2003).
# GTEx normal-tissue RNA places KCNH2 (hERG) at 1.0 in GI alongside 0.83 in Heart,
# even though clinical hERG blockade manifests primarily as cardiac QT/TdP toxicity.
TARGET_CLINICAL_HAZARD_WEIGHTS: dict[str, dict[str, float]] = {
    "hERG": {
        "organ-heart": 1.20,
        "organ-brain": 0.20,
        "organ-gi": 0.15,
        "organ-lungs": 0.15,
        "organ-kidney": 0.15,
    },
    "COX-1": {
        "organ-gi": 1.00,
        "organ-kidney": 1.00,
        "organ-heart": 0.40,
        "organ-liver": 0.25,
        "organ-lungs": 0.20,
        "organ-brain": 0.15,
    },
    "ACE": {
        "organ-kidney": 1.00,
        "organ-heart": 0.60,
        "organ-lungs": 0.45,
        "organ-gi": 0.15,
        "organ-brain": 0.15,
        "organ-liver": 0.20,
    },
    "AChE": {
        "organ-brain": 1.00,
        "organ-gi": 0.85,
        "organ-lungs": 0.75,
        "organ-heart": 0.70,
        "organ-kidney": 0.15,
        "organ-liver": 0.15,
    },
}


def get_physiological_state(state_id: str) -> PhysiologicalStateProfile:
    """Resolve and validate a physiological state identifier."""
    if state_id not in PHYSIOLOGICAL_STATES:
        valid = ", ".join(sorted(PHYSIOLOGICAL_STATES.keys()))
        raise ValueError(f"Unknown physiological_state {state_id!r}. Valid options: {valid}.")
    return PHYSIOLOGICAL_STATES[state_id]


def effective_enzyme_organs(
    symbol: str,
    basal_organs: dict[str, float],
    state: PhysiologicalStateProfile,
) -> dict[str, float]:
    """Return effective enzyme organ weights merging clinical relevance and state floors."""
    clinical_mults = TARGET_CLINICAL_HAZARD_WEIGHTS.get(symbol)
    floors = state.organ_weight_floors.get(symbol)
    if not clinical_mults and not floors:
        return dict(basal_organs)

    merged: dict[str, float] = {}
    all_oids = set(basal_organs.keys()) | (set(floors.keys()) if floors else set())
    for oid in all_oids:
        base_val = float(basal_organs.get(oid, 0.0))
        if clinical_mults and oid in clinical_mults:
            base_val *= float(clinical_mults[oid])
        base_val = max(0.0, min(1.0, base_val))
        floor_val = float(floors.get(oid, 0.0)) if floors else 0.0
        merged[oid] = round(max(0.0, min(1.0, max(base_val, floor_val))), 4)
    return merged
