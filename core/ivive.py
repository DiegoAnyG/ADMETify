"""Static in-vitro-to-in-vivo extrapolation (IVIVE) and route exposure scaling."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from core.admet_bridge import AdmetPrediction
from core.chemistry import StandardizedCompound
from core.physiology import PhysiologicalStateProfile, get_physiological_state

STANDARD_BODY_WEIGHT_KG = 70.0
HEPATIC_BLOOD_FLOW_L_PER_H = 97.0  # FDA 2020 Clinical DDI Guidance standard adult Q_H
GUT_ENTEROCYTE_BLOOD_FLOW_L_PER_H = 18.0  # FDA 2020 Clinical DDI Guidance standard adult Q_gut
HERG_SAFETY_MARGIN_MULTIPLIER = 30.0  # ICH S7B / Redfern et al. (2003) 30x hERG safety margin
DEFAULT_KA_PER_H = 6.0  # 0.1 min^-1 conservative static absorption rate constant
DEFAULT_GI_FLUID_VOL_L = 0.25  # USP/FDA 250 mL standard dosing volume
REFERENCE_UNBOUND_UM = 10.0
REFERENCE_GUT_LUMEN_UM = 1000.0
REFERENCE_DOSE_MG = 100.0
SUPPORTED_ROUTES: tuple[str, ...] = ("oral", "iv")

_ORGAN_EXPOSURE_COMPARTMENT: dict[str, str] = {
    "organ-liver": "hepatic",
    "organ-gi": "gi",
    "organ-brain": "bbb",
    "organ-kidney": "renal",
    "organ-heart": "systemic",
    "organ-lungs": "systemic",
}


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def normalize_route(route: str | None) -> str:
    """Normalize dosing route names to canonical 'oral' or 'iv'."""
    if route is None or not str(route).strip():
        return "oral"
    norm = str(route).strip().lower()
    if norm in {"oral", "po", "per_os", "enteral"}:
        return "oral"
    if norm in {"iv", "intravenous", "i.v."}:
        return "iv"
    raise ValueError(f"Unsupported administration route {route!r}. Choose from: {SUPPORTED_ROUTES}.")


def _conc_to_scale(
    conc_um: float,
    ref_um: float,
    low: float = 0.60,
    high: float = 1.30,
    slope: float = 0.16,
) -> float:
    ratio = max(1e-4, conc_um) / max(1e-6, ref_um)
    return round(_clamp(1.0 + slope * math.log10(ratio), low, high), 4)


@dataclass(frozen=True)
class IviveExposure:
    """Static plasma, portal-hepatic, and GI-lumen unbound exposure scaling for a compound."""

    canonical_smiles: str
    route: str
    dose_mg: float | None
    mw: float
    fraction_absorbed_fa: float
    oral_bioavailability_f: float
    fraction_unbound_plasma: float
    vdss_l: float
    systemic_cmax_total_uM: float | None
    systemic_cmax_unbound_uM: float | None
    hepatic_portal_inlet_uM: float | None
    systemic_scale: float
    hepatic_scale: float
    gi_scale: float
    bbb_scale: float
    renal_scale: float
    dili_dose_burden_multiplier: float
    notes: str

    def scale_for_organ(self, organ_id: str) -> float:
        """Return the dimensionless exposure multiplier for a canonical organ node."""
        if self.dose_mg is None:
            return 1.0
        comp = _ORGAN_EXPOSURE_COMPARTMENT.get(organ_id, "systemic")
        if comp == "hepatic":
            return self.hepatic_scale
        if comp == "gi":
            return self.gi_scale
        if comp == "bbb":
            return self.bbb_scale
        if comp == "renal":
            return self.renal_scale
        return self.systemic_scale

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable IVIVE exposure breakdown."""
        return {
            "canonical_smiles": self.canonical_smiles,
            "route": self.route,
            "dose_mg": None if self.dose_mg is None else round(self.dose_mg, 4),
            "mw": round(self.mw, 2),
            "fraction_absorbed_fa": round(self.fraction_absorbed_fa, 4),
            "oral_bioavailability_f": round(self.oral_bioavailability_f, 4),
            "fraction_unbound_plasma": round(self.fraction_unbound_plasma, 4),
            "vdss_l": round(self.vdss_l, 2),
            "systemic_cmax_total_uM": (
                None if self.systemic_cmax_total_uM is None else round(self.systemic_cmax_total_uM, 4)
            ),
            "systemic_cmax_unbound_uM": (
                None if self.systemic_cmax_unbound_uM is None else round(self.systemic_cmax_unbound_uM, 4)
            ),
            "hepatic_portal_inlet_uM": (
                None if self.hepatic_portal_inlet_uM is None else round(self.hepatic_portal_inlet_uM, 4)
            ),
            "organ_scales": {
                "systemic": round(self.systemic_scale, 4),
                "hepatic": round(self.hepatic_scale, 4),
                "gi": round(self.gi_scale, 4),
                "bbb": round(self.bbb_scale, 4),
                "renal": round(self.renal_scale, 4),
            },
            "dili_dose_burden_multiplier": round(self.dili_dose_burden_multiplier, 4),
            "notes": self.notes,
        }


def estimate_ivive_exposure(
    compound: StandardizedCompound,
    admet: AdmetPrediction,
    *,
    dose_mg: float | None = None,
    route: str | None = "oral",
    physiological_state: str | PhysiologicalStateProfile | None = None,
) -> IviveExposure:
    """Estimate systemic, portal-hepatic, and GI unbound exposure scaling from dose and route.

    When ``dose_mg`` is ``None``, returns neutral unit multipliers (``1.0``) to preserve
    hazard-only screening scores. When ``dose_mg`` is supplied:
    - ``route='iv'`` sets bioavailability F = 1.0 and bypasses the GI lumen/portal first-pass spike.
    - ``route='oral'`` applies gut absorption (F_a), oral bioavailability (F), and FDA static
      portal inlet concentration ``I_in,max,u = f_up * (C_max + F_a * k_a * Dose / Q_H)``.
    """
    route_norm = normalize_route(route)
    state = (
        physiological_state
        if isinstance(physiological_state, PhysiologicalStateProfile)
        else get_physiological_state(physiological_state or "healthy_basal")
    )

    mw = float(compound.descriptors.get("mw", 300.0))
    pk = getattr(admet, "pk_properties", {}) or {}
    raw_fa = float(pk.get("intestinal_absorption", admet.access_factors.get("gi_access", 0.8)))
    raw_f = float(pk.get("oral_bioavailability", admet.access_factors.get("systemic_access", 0.6)))
    raw_fup = float(pk.get("fraction_unbound_plasma", 0.25))
    raw_vdss_l_kg = float(pk.get("vdss_l_per_kg", 0.8))

    fa = 1.0 if route_norm == "iv" else _clamp(raw_fa, 0.10, 0.98)
    f_bio = 1.0 if route_norm == "iv" else _clamp(raw_f, 0.05, 0.98)
    fup = _clamp(raw_fup, 0.005, 0.98)
    vdss_l = _clamp(raw_vdss_l_kg, 0.07, 30.0) * STANDARD_BODY_WEIGHT_KG

    if dose_mg is None:
        return IviveExposure(
            canonical_smiles=compound.canonical_smiles,
            route=route_norm,
            dose_mg=None,
            mw=mw,
            fraction_absorbed_fa=fa,
            oral_bioavailability_f=f_bio,
            fraction_unbound_plasma=fup,
            vdss_l=vdss_l,
            systemic_cmax_total_uM=None,
            systemic_cmax_unbound_uM=None,
            hepatic_portal_inlet_uM=None,
            systemic_scale=1.0,
            hepatic_scale=1.0,
            gi_scale=1.0,
            bbb_scale=1.0,
            renal_scale=1.0,
            dili_dose_burden_multiplier=1.0,
            notes="No daily dose supplied; neutral unit exposure scaling (1.0x) applied.",
        )

    dose_val = float(dose_mg)
    if dose_val <= 0.0:
        raise ValueError(f"dose_mg must be positive, got {dose_mg!r}.")

    # Adjust hepatic first-pass survival and clearance accumulation under pathological organ states.
    systemic_clearance_accum = 1.0
    renal_accum = 1.0
    f_effective = f_bio
    if state.state_id == "hepatic_impairment":
        if route_norm == "oral":
            f_effective = min(0.98, f_bio + 0.35 * (1.0 - f_bio))
        systemic_clearance_accum = 1.35
    elif state.state_id == "renal_impairment":
        systemic_clearance_accum = 1.20
        renal_accum = 1.35
    elif state.state_id == "acute_inflammation":
        systemic_clearance_accum = 1.15

    dose_umol = (dose_val * 1000.0) / max(mw, 50.0)
    cmax_total_um = (dose_umol * f_effective / vdss_l) * systemic_clearance_accum
    cmax_unbound_um = fup * cmax_total_um

    if route_norm == "oral":
        portal_component_um = (fa * DEFAULT_KA_PER_H * dose_umol) / HEPATIC_BLOOD_FLOW_L_PER_H
        portal_inlet_unbound_um = fup * (cmax_total_um + portal_component_um)
        gut_lumen_um = (dose_umol * fa) / DEFAULT_GI_FLUID_VOL_L
        gi_scale = _conc_to_scale(gut_lumen_um, REFERENCE_GUT_LUMEN_UM, low=0.65, high=1.30)
    else:
        portal_inlet_unbound_um = cmax_unbound_um
        # IV bypasses GI lumen bolus; only attenuated serosal/vascular transfer reaches enterocytes.
        gi_scale = round(
            _clamp(0.75 * _conc_to_scale(cmax_unbound_um, REFERENCE_UNBOUND_UM, 0.60, 1.30), 0.45, 1.10),
            4,
        )

    systemic_scale = _conc_to_scale(cmax_unbound_um, REFERENCE_UNBOUND_UM, low=0.60, high=1.30)
    hepatic_scale = _conc_to_scale(portal_inlet_unbound_um, REFERENCE_UNBOUND_UM, low=0.60, high=1.30)
    bbb_scale = systemic_scale
    renal_scale = round(_clamp(systemic_scale * renal_accum, 0.60, 1.35), 4)

    # Daily dose DILI burden scaling anchored at 100 mg/day (Lammert et al. 2008 threshold).
    effective_hepatic_dose_mg = dose_val if route_norm == "oral" else dose_val * 0.85
    dili_mult = round(
        _clamp(1.0 + 0.15 * math.log10(max(0.01, effective_hepatic_dose_mg / REFERENCE_DOSE_MG)), 0.70, 1.35),
        4,
    )

    notes = (
        f"{route_norm.upper()} {dose_val:.1f} mg: F={f_effective:.2f}, fu,p={fup:.3f}, "
        f"Vdss={vdss_l:.1f} L -> Cmax,u={cmax_unbound_um:.3f} uM, "
        f"I_in,max,u={portal_inlet_unbound_um:.3f} uM (state={state.state_id})."
    )
    return IviveExposure(
        canonical_smiles=compound.canonical_smiles,
        route=route_norm,
        dose_mg=dose_val,
        mw=mw,
        fraction_absorbed_fa=fa,
        oral_bioavailability_f=f_effective,
        fraction_unbound_plasma=fup,
        vdss_l=vdss_l,
        systemic_cmax_total_uM=cmax_total_um,
        systemic_cmax_unbound_uM=cmax_unbound_um,
        hepatic_portal_inlet_uM=portal_inlet_unbound_um,
        systemic_scale=systemic_scale,
        hepatic_scale=hepatic_scale,
        gi_scale=gi_scale,
        bbb_scale=bbb_scale,
        renal_scale=renal_scale,
        dili_dose_burden_multiplier=dili_mult,
        notes=notes,
    )


def compute_organ_unbound_uM(
    exposure: IviveExposure,
    access_factors: dict[str, float],
    organ_id: str,
) -> float | None:
    """Return estimated unbound concentration (uM) at a specific organ compartment.

    Uses FDA 2020 static IVIVE equations:
    - ``organ-liver``: unbound portal inlet ``I_in,max,u``
    - ``organ-gi``: oral enterocyte unbound concentration ``f_up * (Fa * ka * Dose / Q_gut)`` (or ``Cmax,u`` for IV)
    - ``organ-brain``: ``Cmax,u * bbb_permeability``
    - ``organ-kidney``: ``Cmax,u * renal_access``
    - ``organ-heart`` / ``organ-lungs``: systemic ``Cmax,u``
    """
    if exposure.dose_mg is None or exposure.systemic_cmax_unbound_uM is None:
        return None
    if organ_id == "organ-liver":
        return float(
            exposure.hepatic_portal_inlet_uM
            if exposure.hepatic_portal_inlet_uM is not None
            else exposure.systemic_cmax_unbound_uM
        )
    if organ_id == "organ-gi":
        if exposure.route == "oral":
            dose_umol = (float(exposure.dose_mg) * 1000.0) / max(float(exposure.mw), 50.0)
            return float(
                exposure.fraction_unbound_plasma
                * (exposure.fraction_absorbed_fa * DEFAULT_KA_PER_H * dose_umol / GUT_ENTEROCYTE_BLOOD_FLOW_L_PER_H)
            )
        return float(exposure.systemic_cmax_unbound_uM)
    if organ_id == "organ-brain":
        return float(exposure.systemic_cmax_unbound_uM) * float(access_factors.get("bbb_permeability", 1.0))
    if organ_id == "organ-kidney":
        return float(exposure.systemic_cmax_unbound_uM) * float(access_factors.get("renal_access", 1.0))
    return float(exposure.systemic_cmax_unbound_uM)
