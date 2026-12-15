"""Modular ADMET interface supporting optional admet-ai with an RDKit fallback."""

from __future__ import annotations

import atexit
import importlib.util
import json
import math
import os
import subprocess
from dataclasses import dataclass, field
from typing import Any, Sequence

from core.chemistry import StandardizedCompound

CYP_TARGETS: tuple[str, ...] = ("CYP3A4", "CYP2D6", "CYP2C9", "CYP1A2", "CYP2C19")
ADMET_AI_JSON_PREFIX = "__ADMETIFY_BATCH_JSON__:"
AUXILIARY_TDC_COLS: tuple[str, ...] = (
    "Solubility_AqSolDB",
    "Lipophilicity_AstraZeneca",
    "HydrationFreeEnergy_FreeSolv",
    "Caco2_Wang",
    "PAMPA_NCATS",
    "Half_Life_Obach",
    "Clearance_Hepatocyte_AZ",
    "Clearance_Microsome_AZ",
    "CYP2C9_Substrate_CarbonMangels",
    "CYP2D6_Substrate_CarbonMangels",
    "CYP3A4_Substrate_CarbonMangels",
    "hERG",
    "Carcinogens_Lagunin",
    "Skin_Reaction",
    "NR-AhR",
    "NR-AR",
    "NR-AR-LBD",
    "NR-Aromatase",
    "NR-ER",
    "NR-ER-LBD",
    "NR-PPAR-gamma",
    "SR-ATAD5",
    "SR-HSE",
)
ADMET_AI_KEEP_COLS: tuple[str, ...] = (
    "BBB_Martins",
    "HIA_Hou",
    "Bioavailability_Ma",
    "DILI",
    "PPBR_AZ",
    "VDss_Lombardo",
    "Pgp_Broccatelli",
    "AMES",
    "ClinTox",
    "LD50_Zhu",
    "SR-ARE",
    "SR-MMP",
    "SR-p53",
    "CYP3A4_Veith",
    "CYP2D6_Veith",
    "CYP2C9_Veith",
    "CYP1A2_Veith",
    "CYP2C19_Veith",
) + AUXILIARY_TDC_COLS


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _safe_float(raw: Any, default: float) -> float:
    if raw is None:
        return default
    try:
        val = float(raw)
        return default if not math.isfinite(val) else val
    except (TypeError, ValueError):
        return default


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
    toxicity_endpoints: dict[str, float] = field(default_factory=dict)
    auxiliary_tdc_endpoints: dict[str, float] = field(default_factory=dict)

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
            "toxicity_endpoints": {k: round(v, 4) for k, v in self.toxicity_endpoints.items()},
            "auxiliary_tdc_endpoints": {
                k: round(v, 4) for k, v in self.auxiliary_tdc_endpoints.items()
            },
            "descriptors": dict(self.descriptors),
            "notes": self.notes,
        }


class AdmetBridge:
    """Resolves ADME access factors using admet-ai when available or RDKit heuristics."""

    def __init__(
        self,
        prefer_ml: bool = True,
        python_executable: str | None = None,
        persistent_worker: bool = False,
    ) -> None:
        self.prefer_ml = prefer_ml
        self.python_executable = python_executable or os.environ.get("ADMETIFY_ADMET_PYTHON")
        self.persistent_worker = persistent_worker
        self._ml_model: Any | None = None
        self._worker_proc: subprocess.Popen[str] | None = None
        self._cache: dict[str, AdmetPrediction] = {}
        self._backend = self._detect_backend()
        if self.persistent_worker:
            atexit.register(self.close)

    def __enter__(self) -> AdmetBridge:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Terminate an active persistent admet-ai worker subprocess if running."""
        proc = self._worker_proc
        self._worker_proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                if proc.stdin is not None:
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        proc.kill()
        except OSError:
            pass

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
        """Predict ADME organ-access gates and toxicity flags for a single compound."""
        return self.predict_batch([compound])[0]

    def predict_batch(
        self,
        compounds: Sequence[StandardizedCompound],
        chunk_size: int = 1024,
    ) -> list[AdmetPrediction]:
        """Batch-predict ADME properties, reusing cached results by canonical SMILES."""
        comp_list = list(compounds)
        if not comp_list:
            return []

        uncached_by_smiles: dict[str, StandardizedCompound] = {}
        for cmpd in comp_list:
            if cmpd.canonical_smiles not in self._cache and cmpd.canonical_smiles not in uncached_by_smiles:
                uncached_by_smiles[cmpd.canonical_smiles] = cmpd

        if uncached_by_smiles:
            if self._backend == "admet_ai":
                uncached_smiles = list(uncached_by_smiles.keys())
                try:
                    if self.python_executable and importlib.util.find_spec("admet_ai") is None:
                        if self.persistent_worker:
                            rows = self._run_admet_ai_persistent_worker(
                                uncached_smiles, chunk_size=chunk_size
                            )
                        else:
                            rows = self._run_admet_ai_batch_subprocess(
                                uncached_smiles, chunk_size=chunk_size
                            )
                    else:
                        rows = self._run_admet_ai_batch_inprocess(uncached_smiles, chunk_size=chunk_size)
                    for smi, cmpd in uncached_by_smiles.items():
                        row = rows.get(smi)
                        if isinstance(row, dict) and row:
                            self._cache[smi] = self._build_admet_ai_prediction(cmpd, row)
                        else:
                            self._cache[smi] = self._predict_with_rdkit_fallback(cmpd)
                except Exception as exc:
                    results: list[AdmetPrediction] = []
                    for cmpd in comp_list:
                        cached = self._cache.get(cmpd.canonical_smiles)
                        if cached is not None:
                            results.append(cached)
                        else:
                            fallback = self._predict_with_rdkit_fallback(cmpd)
                            results.append(
                                AdmetPrediction(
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
                            )
                    return results
            else:
                for smi, cmpd in uncached_by_smiles.items():
                    self._cache[smi] = self._predict_with_rdkit_fallback(cmpd)

        return [self._cache[cmpd.canonical_smiles] for cmpd in comp_list]

    def _build_admet_ai_prediction(
        self,
        compound: StandardizedCompound,
        preds: dict[str, Any],
    ) -> AdmetPrediction:
        fallback = self._predict_with_rdkit_fallback(compound)
        bbb = _clamp(_safe_float(preds.get("BBB_Martins"), fallback.access_factors["bbb_permeability"]))
        hia = _clamp(_safe_float(preds.get("HIA_Hou"), fallback.access_factors["gi_access"]))
        bioavail = _clamp(
            _safe_float(preds.get("Bioavailability_Ma"), fallback.access_factors["systemic_access"])
        )
        dili = _clamp(_safe_float(preds.get("DILI"), fallback.hepatotoxicity_risk))

        ppbr_raw = preds.get("PPBR_AZ")
        if ppbr_raw is not None and math.isfinite(float(ppbr_raw)):
            ppbr_val = float(ppbr_raw)
            ppbr_frac = ppbr_val / 100.0 if ppbr_val > 1.0 else ppbr_val
            fup = _clamp(1.0 - ppbr_frac, 0.005, 0.98)
        else:
            fup = fallback.pk_properties["fraction_unbound_plasma"]

        vdss_raw = preds.get("VDss_Lombardo")
        vdss_note = ""
        if vdss_raw is not None and math.isfinite(float(vdss_raw)) and float(vdss_raw) >= 0.07:
            vdss_l_kg = _clamp(float(vdss_raw), 0.07, 30.0)
        else:
            vdss_l_kg = fallback.pk_properties["vdss_l_per_kg"]
            if vdss_raw is not None:
                vdss_note = " VDss_Lombardo <= 0.07 undershoot replaced by RDKit proxy."

        pk_props: dict[str, float] = {
            "fraction_unbound_plasma": round(fup, 4),
            "vdss_l_per_kg": round(vdss_l_kg, 4),
            "oral_bioavailability": round(_clamp(bioavail, 0.05, 0.98), 4),
            "intestinal_absorption": round(_clamp(hia, 0.10, 0.98), 4),
        }
        pgp_raw = preds.get("Pgp_Broccatelli")
        if pgp_raw is not None and math.isfinite(float(pgp_raw)):
            pk_props["pgp_efflux_prob"] = round(_clamp(float(pgp_raw)), 4)

        cyp_probs: dict[str, float | None] = {}
        for cyp in CYP_TARGETS:
            raw = preds.get(f"{cyp}_Veith")
            cyp_probs[cyp] = (
                None
                if raw is None or not math.isfinite(float(raw))
                else round(_clamp(float(raw)), 4)
            )

        tox_endpoints: dict[str, float] = {}
        tox_map = (
            ("AMES", "ames", False),
            ("ClinTox", "clintox", False),
            ("LD50_Zhu", "ld50_zhu", True),
            ("SR-ARE", "sr_are", False),
            ("SR-MMP", "sr_mmp", False),
            ("SR-p53", "sr_p53", False),
        )
        for src_col, dst_key, unbounded in tox_map:
            raw_tox = preds.get(src_col)
            if raw_tox is not None and math.isfinite(float(raw_tox)):
                val = float(raw_tox)
                tox_endpoints[dst_key] = round(val if unbounded else _clamp(val), 4)

        aux_endpoints: dict[str, float] = {}
        for col in AUXILIARY_TDC_COLS:
            raw_aux = preds.get(col)
            if raw_aux is not None and math.isfinite(float(raw_aux)):
                aux_endpoints[col] = round(float(raw_aux), 4)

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
            pk_properties=pk_props,
            toxicity_endpoints=tox_endpoints,
            auxiliary_tdc_endpoints=aux_endpoints,
            descriptors=dict(compound.descriptors),
            notes=(
                "Predictions generated via local admet-ai ML models "
                "(PPBR_AZ, VDss_Lombardo, HIA_Hou, Bioavailability_Ma, BBB_Martins, DILI, "
                "Pgp_Broccatelli, CYP*_Veith; renal_access uses RDKit proxy)."
                f"{vdss_note}"
            ),
        )

    @staticmethod
    def _extract_model_rows(res: Any, chunk: list[str]) -> dict[str, dict[str, float | None]]:
        rows: dict[str, dict[str, float | None]] = {}
        if hasattr(res, "columns") and hasattr(res, "to_dict"):
            cols = [c for c in ADMET_AI_KEEP_COLS if c in res.columns]
            sub = res[cols]
            if len(sub) == len(chunk):
                for smi, rec in zip(chunk, sub.to_dict(orient="records")):
                    rows[smi] = {
                        k: (None if v is None or not math.isfinite(float(v)) else float(v))
                        for k, v in rec.items()
                    }
            else:
                for smi in chunk:
                    if smi in sub.index:
                        rec = sub.loc[smi]
                        rows[smi] = {
                            k: (None if rec[k] is None or not math.isfinite(float(rec[k])) else float(rec[k]))
                            for k in cols
                        }
        elif isinstance(res, dict) and chunk:
            smi = chunk[0]
            rows[smi] = {
                k: float(res[k])
                for k in ADMET_AI_KEEP_COLS
                if k in res and res[k] is not None and math.isfinite(float(res[k]))
            }
        return rows

    def _run_admet_ai_batch_inprocess(
        self,
        smiles_list: list[str],
        chunk_size: int = 1024,
    ) -> dict[str, dict[str, float | None]]:
        from admet_ai import ADMETModel  # type: ignore[import-not-found]

        if self._ml_model is None:
            self._ml_model = ADMETModel()
        out: dict[str, dict[str, float | None]] = {}
        for start in range(0, len(smiles_list), max(1, chunk_size)):
            chunk = smiles_list[start : start + chunk_size]
            res = self._ml_model.predict(smiles=chunk[0] if len(chunk) == 1 else chunk)
            out.update(self._extract_model_rows(res, chunk))
        return out

    def _run_admet_ai_batch_subprocess(
        self,
        smiles_list: list[str],
        chunk_size: int = 1024,
    ) -> dict[str, dict[str, float | None]]:
        assert self.python_executable is not None
        keep_cols_json = json.dumps(list(ADMET_AI_KEEP_COLS))
        script = (
            "import contextlib, json, math, sys\n"
            f"KEEP_COLS = {keep_cols_json}\n"
            "payload = json.loads(sys.stdin.read())\n"
            "smiles_list = payload['smiles']\n"
            "chunk_size = max(1, int(payload.get('chunk_size', 1024)))\n"
            "out = {}\n"
            "with contextlib.redirect_stdout(sys.stderr):\n"
            "    from admet_ai import ADMETModel\n"
            "    model = ADMETModel()\n"
            "    for start in range(0, len(smiles_list), chunk_size):\n"
            "        chunk = smiles_list[start:start + chunk_size]\n"
            "        res = model.predict(smiles=chunk[0] if len(chunk) == 1 else chunk)\n"
            "        if hasattr(res, 'columns') and hasattr(res, 'to_dict'):\n"
            "            cols = [c for c in KEEP_COLS if c in res.columns]\n"
            "            sub = res[cols]\n"
            "            if len(sub) == len(chunk):\n"
            "                for smi, rec in zip(chunk, sub.to_dict(orient='records')):\n"
            "                    out[smi] = {k: (None if v is None or not math.isfinite(float(v)) else float(v)) for k, v in rec.items()}\n"
            "            else:\n"
            "                for smi in chunk:\n"
            "                    if smi in sub.index:\n"
            "                        rec = sub.loc[smi]\n"
            "                        out[smi] = {k: (None if rec[k] is None or not math.isfinite(float(rec[k])) else float(rec[k])) for k in cols}\n"
            "        elif isinstance(res, dict) and chunk:\n"
            "            out[chunk[0]] = {k: float(res[k]) for k in KEEP_COLS if k in res and res[k] is not None and math.isfinite(float(res[k]))}\n"
            f"print({ADMET_AI_JSON_PREFIX!r} + json.dumps(out))\n"
        )
        proc = subprocess.run(
            [self.python_executable, "-c", script],
            input=json.dumps({"smiles": smiles_list, "chunk_size": chunk_size}),
            capture_output=True,
            text=True,
            timeout=600,
            check=True,
        )
        return self._parse_batch_stdout(proc.stdout)

    def _spawn_persistent_worker(self) -> subprocess.Popen[str]:
        assert self.python_executable is not None
        keep_cols_json = json.dumps(list(ADMET_AI_KEEP_COLS))
        script = (
            "import contextlib, json, math, sys\n"
            f"KEEP_COLS = {keep_cols_json}\n"
            "with contextlib.redirect_stdout(sys.stderr):\n"
            "    from admet_ai import ADMETModel\n"
            "    model = ADMETModel()\n"
            "for raw_line in sys.stdin:\n"
            "    line = raw_line.strip()\n"
            "    if not line:\n"
            "        continue\n"
            "    payload = json.loads(line)\n"
            "    smiles_list = payload['smiles']\n"
            "    chunk_size = max(1, int(payload.get('chunk_size', 1024)))\n"
            "    out = {}\n"
            "    with contextlib.redirect_stdout(sys.stderr):\n"
            "        for start in range(0, len(smiles_list), chunk_size):\n"
            "            chunk = smiles_list[start:start + chunk_size]\n"
            "            res = model.predict(smiles=chunk[0] if len(chunk) == 1 else chunk)\n"
            "            if hasattr(res, 'columns') and hasattr(res, 'to_dict'):\n"
            "                cols = [c for c in KEEP_COLS if c in res.columns]\n"
            "                sub = res[cols]\n"
            "                if len(sub) == len(chunk):\n"
            "                    for smi, rec in zip(chunk, sub.to_dict(orient='records')):\n"
            "                        out[smi] = {k: (None if v is None or not math.isfinite(float(v)) else float(v)) for k, v in rec.items()}\n"
            "                else:\n"
            "                    for smi in chunk:\n"
            "                        if smi in sub.index:\n"
            "                            rec = sub.loc[smi]\n"
            "                            out[smi] = {k: (None if rec[k] is None or not math.isfinite(float(rec[k])) else float(rec[k])) for k in cols}\n"
            "            elif isinstance(res, dict) and chunk:\n"
            "                out[chunk[0]] = {k: float(res[k]) for k in KEEP_COLS if k in res and res[k] is not None and math.isfinite(float(res[k]))}\n"
            f"    sys.stdout.write({ADMET_AI_JSON_PREFIX!r} + json.dumps(out) + '\\n')\n"
            "    sys.stdout.flush()\n"
        )
        return subprocess.Popen(
            [self.python_executable, "-u", "-c", script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def _run_admet_ai_persistent_worker(
        self,
        smiles_list: list[str],
        chunk_size: int = 1024,
    ) -> dict[str, dict[str, float | None]]:
        req = json.dumps({"smiles": smiles_list, "chunk_size": chunk_size}) + "\n"
        for attempt in range(2):
            if self._worker_proc is None or self._worker_proc.poll() is not None:
                self.close()
                self._worker_proc = self._spawn_persistent_worker()
            proc = self._worker_proc
            assert proc.stdin is not None and proc.stdout is not None
            try:
                proc.stdin.write(req)
                proc.stdin.flush()
                while True:
                    line = proc.stdout.readline()
                    if line == "":
                        raise EOFError("Persistent admet-ai worker closed stdout unexpectedly.")
                    if line.startswith(ADMET_AI_JSON_PREFIX):
                        return dict(json.loads(line[len(ADMET_AI_JSON_PREFIX) :]))
            except (OSError, EOFError, ValueError):
                self.close()
                if attempt == 1:
                    raise
        raise RuntimeError("Persistent admet-ai worker failed.")

    @staticmethod
    def _parse_batch_stdout(stdout_text: str) -> dict[str, dict[str, Any]]:
        for line in reversed(stdout_text.splitlines()):
            if line.startswith(ADMET_AI_JSON_PREFIX):
                return dict(json.loads(line[len(ADMET_AI_JSON_PREFIX) :]))
        stripped = stdout_text.strip()
        if stripped.startswith("{"):
            return dict(json.loads(stripped))
        raise ValueError("Missing __ADMETIFY_BATCH_JSON__ marker in admet-ai subprocess output.")

    def _run_admet_ai_subprocess(self, smiles: str) -> dict[str, Any]:
        return self._run_admet_ai_batch_subprocess([smiles]).get(smiles, {})

    def _predict_with_rdkit_fallback(self, compound: StandardizedCompound) -> AdmetPrediction:
        d = compound.descriptors
        mw = float(d["mw"])
        logp = float(d["logp"])
        tpsa = float(d["tpsa"])
        hbd = float(d["hbd"])
        rotb = float(d["rotatable_bonds"])
        formal_charge = int(d.get("formal_charge", 0))
        perm_charge_atoms = int(d.get("permanent_charge_atoms", 0))
        acidic_groups = int(d.get("acidic_groups", 0))

        # BBB permeability heuristic (Clark 2003 / Pajouhesh & Lenz 2005):
        # Permanently charged cations and pH 7.4 ionized organic acids have restricted passive BBB access.
        mw_pen = max(0.0, (mw - 420.0) / 250.0)
        tpsa_pen = max(0.0, (tpsa - 90.0) / 90.0)
        hbd_pen = max(0.0, (hbd - 3.0) * 0.18)
        logp_pen = max(0.0, (logp - 4.5) * 0.12) + max(0.0, (-0.5 - logp) * 0.12)
        charge_pen = 0.72 if (abs(formal_charge) > 0 or perm_charge_atoms > 0) else 0.0
        acid_pen = 0.35 if acidic_groups > 0 else 0.0
        bbb = _clamp(
            0.92 - 0.38 * mw_pen - 0.45 * tpsa_pen - hbd_pen - logp_pen - charge_pen - acid_pen,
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
        if acidic_groups > 0 and logp > 0.5:
            # Anionic organic acids bind strongly to serum albumin at physiological pH 7.4.
            fup = _clamp(fup / (1.0 + 3.5 * _clamp(logp, 0.0, 5.0)), 0.005, 0.95)
        if acidic_groups > 0:
            # Ionized carboxylates/sulfonates are largely confined to plasma and extracellular fluid.
            vdss_l_kg = _clamp(0.14 + 0.06 * _clamp(logp, 0.0, 4.0), 0.10, 0.65)
        else:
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
