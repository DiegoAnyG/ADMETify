"""Modular ADMET interface supporting optional admet-ai with an RDKit fallback."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
from dataclasses import dataclass, field
from typing import Any

from core.chemistry import StandardizedCompound

CYP_TARGETS: tuple[str, ...] = ("CYP3A4", "CYP2D6", "CYP2C9", "CYP1A2", "CYP2C19")


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


@dataclass(frozen=True)
class AdmetPrediction:
    """ADME organ-access factors and hepatotoxicity/CYP signals for a compound."""

    canonical_smiles: str
    backend: str
    data_status: str
    access_factors: dict[str, float]
    hepatotoxicity_risk: float
    cyp_inhibition_probs: dict[str, float | None]
    descriptors: dict[str, float]
    notes: str
    pk_properties: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "canonical_smiles": self.canonical_smiles,
            "backend": self.backend,
            "data_status": self.data_status,
            "access_factors": {k: round(v, 4) for k, v in self.access_factors.items()},
            "hepatotoxicity_risk": round(self.hepatotoxicity_risk, 4),
            "cyp_inhibition_probs": {
                k: (None if v is None else round(v, 4))
                for k, v in self.cyp_inhibition_probs.items()
            },
            "pk_properties": {k: round(v, 4) for k, v in self.pk_properties.items()},
            "descriptors": dict(self.descriptors),
            "notes": self.notes,
        }


class AdmetBridge:
    """Resolves ADME access factors using admet-ai when available or RDKit heuristics."""

    def __init__(
        self,
        prefer_ml: bool = True,
        python_executable: str | None = None,
    ) -> None:
        self.prefer_ml = prefer_ml
        self.python_executable = python_executable or os.environ.get("ADMETIFY_ADMET_PYTHON")
        self._ml_model: Any | None = None
        self._backend = self._detect_backend()

    @property
    def backend_name(self) -> str:
        """Return active ADMET backend identifier ('admet_ai' or 'rdkit_fallback')."""
        return self._backend

    def _detect_backend(self) -> str:
        if not self.prefer_ml:
            return "rdkit_fallback"
        if self.python_executable and self._probe_external_admet_ai(self.python_executable):
            return "admet_ai"
        if importlib.util.find_spec("admet_ai") is not None:
            return "admet_ai"
        return "rdkit_fallback"

    @staticmethod
    def _probe_external_admet_ai(python_bin: str) -> bool:
        try:
            proc = subprocess.run(
                [python_bin, "-c", "import admet_ai"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            return proc.returncode == 0
        except OSError:
            return False
        except subprocess.SubprocessError:
            return False

    def predict(self, compound: StandardizedCompound) -> AdmetPrediction:
        """Predict ADME organ-access gates and toxicity flags for a compound."""
        if self._backend == "admet_ai":
            try:
                return self._predict_with_admet_ai(compound)
            except Exception as exc:
                fallback = self._predict_with_rdkit_fallback(compound)
                return AdmetPrediction(
                    canonical_smiles=fallback.canonical_smiles,
                    backend="rdkit_fallback",
                    data_status="rdkit_heuristic_fallback",
                    access_factors=fallback.access_factors,
                    hepatotoxicity_risk=fallback.hepatotoxicity_risk,
                    cyp_inhibition_probs=fallback.cyp_inhibition_probs,
                    descriptors=fallback.descriptors,
                    pk_properties=fallback.pk_properties,
                    notes=f"{fallback.notes} (admet-ai fallback triggered: {exc})",
                )
        return self._predict_with_rdkit_fallback(compound)

    def _predict_with_admet_ai(self, compound: StandardizedCompound) -> AdmetPrediction:
        preds: dict[str, Any]
        if self.python_executable and importlib.util.find_spec("admet_ai") is None:
            preds = self._run_admet_ai_subprocess(compound.canonical_smiles)
        else:
            preds = self._run_admet_ai_inprocess(compound.canonical_smiles)

        fallback = self._predict_with_rdkit_fallback(compound)
        bbb = float(_clamp(float(preds.get("BBB_Martins", fallback.access_factors["bbb_permeability"]))))
        hia = float(_clamp(float(preds.get("HIA_Hou", fallback.access_factors["gi_access"]))))
        bioavail = float(_clamp(float(preds.get("Bioavailability_Ma", fallback.access_factors["systemic_access"]))))
        dili = float(_clamp(float(preds.get("DILI", fallback.hepatotoxicity_risk))))

        cyp_probs: dict[str, float | None] = {}
        for cyp in CYP_TARGETS:
            key = f"{cyp}_Veith"
            raw = preds.get(key)
            cyp_probs[cyp] = None if raw is None else round(_clamp(float(raw)), 4)

        access = {
            "bbb_permeability": round(bbb, 4),
            "gi_access": round(hia, 4),
            "hepatic_access": round(_clamp(0.55 * hia + 0.45 * bioavail, 0.25, 0.98), 4),
            "systemic_access": round(_clamp(bioavail, 0.15, 0.98), 4),
            "renal_access": fallback.access_factors["renal_access"],
        }
        return AdmetPrediction(
            canonical_smiles=compound.canonical_smiles,
            backend="admet_ai",
            data_status="ml_predicted",
            access_factors=access,
            hepatotoxicity_risk=round(dili, 4),
            cyp_inhibition_probs=cyp_probs,
            descriptors=dict(compound.descriptors),
            notes="Predictions generated via local admet-ai ML models (renal_access uses RDKit proxy).",
        )

    def _run_admet_ai_inprocess(self, smiles: str) -> dict[str, Any]:
        from admet_ai import ADMETModel  # type: ignore[import-not-found]

        if self._ml_model is None:
            self._ml_model = ADMETModel()
        result = self._ml_model.predict(smiles=smiles)
        if hasattr(result, "to_dict"):
            return dict(result.to_dict())
        return dict(result)

    def _run_admet_ai_subprocess(self, smiles: str) -> dict[str, Any]:
        assert self.python_executable is not None
        script = (
            "import json, sys; "
            "from admet_ai import ADMETModel; "
            "m = ADMETModel(); "
            "r = m.predict(smiles=sys.argv[1]); "
            "print(json.dumps(r.to_dict() if hasattr(r, 'to_dict') else dict(r)))"
        )
        proc = subprocess.run(
            [self.python_executable, "-c", script, smiles],
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        )
        return json.loads(proc.stdout.strip())

    def _predict_with_rdkit_fallback(self, compound: StandardizedCompound) -> AdmetPrediction:
        d = compound.descriptors
        mw = float(d["mw"])
        logp = float(d["logp"])
        tpsa = float(d["tpsa"])
        hbd = float(d["hbd"])
        rotb = float(d["rotatable_bonds"])
        formal_charge = int(d.get("formal_charge", 0))
        perm_charge_atoms = int(d.get("permanent_charge_atoms", 0))

        # BBB permeability heuristic (Clark 2003 / Pajouhesh & Lenz 2005):
        # Permanently charged quaternary ammonium cations and net-charged ions do not passively cross the BBB.
        mw_pen = max(0.0, (mw - 420.0) / 250.0)
        tpsa_pen = max(0.0, (tpsa - 90.0) / 90.0)
        hbd_pen = max(0.0, (hbd - 3.0) * 0.18)
        logp_pen = max(0.0, (logp - 4.5) * 0.12) + max(0.0, (-0.5 - logp) * 0.12)
        charge_pen = 0.72 if (abs(formal_charge) > 0 or perm_charge_atoms > 0) else 0.0
        bbb = _clamp(
            0.92 - 0.38 * mw_pen - 0.45 * tpsa_pen - hbd_pen - logp_pen - charge_pen,
            0.05,
            0.95,
        )

        # Oral/GI absorption heuristic (Lipinski + Veber)
        gi_pen = (
            max(0.0, (tpsa - 140.0) / 100.0) * 0.45
            + max(0.0, (rotb - 10.0) / 10.0) * 0.20
            + max(0.0, (mw - 500.0) / 300.0) * 0.30
            + max(0.0, (hbd - 5.0) * 0.12)
        )
        gi_access = _clamp(0.92 - gi_pen, 0.15, 0.95)

        # Hepatic first-pass exposure increases with GI uptake and moderate lipophilicity
        lipo_liver = _clamp((logp + 1.0) / 5.0, 0.2, 1.0)
        hepatic_access = _clamp(0.30 + 0.45 * gi_access + 0.20 * lipo_liver, 0.30, 0.95)

        # Systemic vascular access for lungs/heart
        systemic_access = _clamp(0.25 + 0.70 * gi_access, 0.20, 0.95)

        # Renal clearance access favors lower MW and lower lipophilicity
        renal_access = _clamp(
            0.85 - max(0.0, (logp - 1.5) * 0.10) - max(0.0, (mw - 350.0) / 500.0) * 0.35,
            0.20,
            0.95,
        )

        # Pfizer 3/75 physicochemical hepatotoxicity risk heuristic (LogP > 3 and TPSA < 75)
        lipo_risk = _clamp((logp - 1.5) / 3.5, 0.0, 1.0)
        low_tpsa_risk = _clamp((90.0 - tpsa) / 70.0, 0.0, 1.0)
        hep_risk = _clamp(0.15 + 0.55 * lipo_risk * low_tpsa_risk, 0.10, 0.90)

        # Physicochemical PK heuristics for static IVIVE (fraction unbound, Vdss, F, Fa)
        logp_ppb = _clamp((logp - 0.5) / 4.5, 0.0, 1.0)
        fup = _clamp(0.85 - 0.72 * logp_ppb - 0.05 * max(0.0, mw - 350.0) / 300.0, 0.01, 0.95)
        vdss_l_kg = _clamp(0.25 * (10.0 ** (_clamp(logp, -1.0, 4.5) * 0.25)), 0.10, 15.0)
        first_pass_extraction = 0.30 * _clamp((logp - 1.5) / 4.0, 0.0, 1.0)
        oral_f = _clamp(gi_access * (1.0 - first_pass_extraction), 0.10, 0.95)

        return AdmetPrediction(
            canonical_smiles=compound.canonical_smiles,
            backend="rdkit_fallback",
            data_status="rdkit_heuristic_fallback",
            access_factors={
                "bbb_permeability": round(bbb, 4),
                "gi_access": round(gi_access, 4),
                "hepatic_access": round(hepatic_access, 4),
                "systemic_access": round(systemic_access, 4),
                "renal_access": round(renal_access, 4),
            },
            hepatotoxicity_risk=round(hep_risk, 4),
            cyp_inhibition_probs={cyp: None for cyp in CYP_TARGETS},
            pk_properties={
                "fraction_unbound_plasma": round(fup, 4),
                "vdss_l_per_kg": round(vdss_l_kg, 4),
                "oral_bioavailability": round(oral_f, 4),
                "intestinal_absorption": round(gi_access, 4),
            },
            descriptors=dict(compound.descriptors),
            notes=(
                "RDKit physicochemical heuristic fallback active (admet-ai not loaded); "
                "ML CYP inhibition probabilities are omitted (None)."
            ),
        )
