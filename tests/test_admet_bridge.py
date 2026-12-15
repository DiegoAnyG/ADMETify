"""Unit tests for the modular ADMET bridge, batching, caching, and RDKit fallback."""

from __future__ import annotations

import json
import subprocess

from core.admet_bridge import ADMET_AI_JSON_PREFIX, CYP_TARGETS, AdmetBridge
from core.chemistry import standardize_smiles


def test_admet_bridge_rdkit_fallback_contract():
    bridge = AdmetBridge(prefer_ml=False)
    assert bridge.backend_name == "rdkit_fallback"

    compound = standardize_smiles("CN1C(=O)CN=C(c2ccccc2)c3cc(Cl)ccc31", name="Diazepam")
    pred = bridge.predict(compound)

    assert pred.backend == "rdkit_fallback"
    assert pred.data_status == "rdkit_heuristic_fallback"
    for gate in ("bbb_permeability", "gi_access", "hepatic_access", "systemic_access", "renal_access"):
        assert 0.0 <= pred.access_factors[gate] <= 1.0
    assert 0.0 <= pred.hepatotoxicity_risk <= 1.0
    # Fallback mode must never fabricate ML CYP probabilities.
    assert set(pred.cyp_inhibition_probs.keys()) == set(CYP_TARGETS)
    assert all(val is None for val in pred.cyp_inhibition_probs.values())
    for pk_key in ("fraction_unbound_plasma", "vdss_l_per_kg", "oral_bioavailability", "intestinal_absorption"):
        assert pk_key in pred.pk_properties


def test_bbb_permeability_distinguishes_cns_penetrant_from_large_polar_drug():
    bridge = AdmetBridge(prefer_ml=False)
    diazepam = standardize_smiles("CN1C(=O)CN=C(c2ccccc2)c3cc(Cl)ccc31", name="Diazepam")
    atazanavir = standardize_smiles(
        "COC(=O)N[C@H](C(=O)N[C@@H](Cc1ccccc1)[C@@H](O)CN(Cc2ccc(-c3ccccn3)cc2)"
        "NC(=O)[C@@H](NC(=O)OC)C(C)(C)C)C(C)(C)C",
        name="Atazanavir",
    )

    pred_cns = bridge.predict(diazepam)
    pred_large = bridge.predict(atazanavir)

    assert pred_cns.access_factors["bbb_permeability"] > pred_large.access_factors["bbb_permeability"]
    assert pred_cns.access_factors["bbb_permeability"] > 0.7
    assert pred_large.access_factors["bbb_permeability"] < 0.35


def test_admet_ai_batch_parsing_stdout_noise_and_caching(monkeypatch):
    monkeypatch.setattr(AdmetBridge, "_probe_external_admet_ai", staticmethod(lambda _: True))
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)

    aspirin = standardize_smiles("CC(=O)Oc1ccccc1C(=O)O", name="Aspirin")
    caffeine = standardize_smiles("Cn1cnc2c1c(=O)n(C)c(=O)n2C", name="Caffeine")
    subprocess_calls: list[list[str]] = []

    fake_payload = {
        aspirin.canonical_smiles: {
            "BBB_Martins": 0.66,
            "HIA_Hou": 0.96,
            "Bioavailability_Ma": 0.88,
            "DILI": 0.67,
            "PPBR_AZ": 63.3,  # % bound -> fup ~ 0.367
            "VDss_Lombardo": -2.7048,  # negative Chemprop undershoot must fall back to RDKit proxy
            "Pgp_Broccatelli": 0.01,
            "CYP3A4_Veith": 0.12,
        },
        caffeine.canonical_smiles: {
            "BBB_Martins": 0.98,
            "HIA_Hou": 0.99,
            "Bioavailability_Ma": 0.97,
            "DILI": 0.93,
            "PPBR_AZ": 21.1,
            "VDss_Lombardo": 0.65,
            "Pgp_Broccatelli": 0.02,
            "CYP1A2_Veith": 0.45,
        },
    }

    def fake_run(cmd, input=None, capture_output=True, text=True, timeout=600, check=True):
        parsed_in = json.loads(input)
        subprocess_calls.append(parsed_in["smiles"])
        noisy_stdout = (
            "GPU available: True\n"
            "LOCAL_RANK: 0\n"
            f"{ADMET_AI_JSON_PREFIX}{json.dumps(fake_payload)}\n"
        )
        return subprocess.CompletedProcess(cmd, 0, stdout=noisy_stdout, stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    bridge = AdmetBridge(prefer_ml=True, python_executable="/fake/admet-python")
    assert bridge.backend_name == "admet_ai"

    preds = bridge.predict_batch([aspirin, caffeine, aspirin])
    assert len(preds) == 3
    assert len(subprocess_calls) == 1
    assert subprocess_calls[0] == [aspirin.canonical_smiles, caffeine.canonical_smiles]

    asp_pred, caf_pred, asp_dup = preds
    assert asp_pred is asp_dup
    assert asp_pred.backend == "admet_ai"
    assert abs(asp_pred.pk_properties["fraction_unbound_plasma"] - 0.367) < 1e-3
    assert asp_pred.pk_properties["vdss_l_per_kg"] >= 0.07
    assert "undershoot replaced" in asp_pred.notes
    assert asp_pred.cyp_inhibition_probs["CYP3A4"] == 0.12

    assert caf_pred.pk_properties["vdss_l_per_kg"] == 0.65
    assert caf_pred.pk_properties["pgp_efflux_prob"] == 0.02
    assert caf_pred.cyp_inhibition_probs["CYP1A2"] == 0.45

    # Subsequent calls hit in-memory cache with zero new subprocess invocations.
    _ = bridge.predict(aspirin)
    assert len(subprocess_calls) == 1


def test_admet_ai_subprocess_error_triggers_graceful_fallback(monkeypatch):
    monkeypatch.setattr(AdmetBridge, "_probe_external_admet_ai", staticmethod(lambda _: True))
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)

    def failing_run(*args, **kwargs):
        raise subprocess.CalledProcessError(1, "admet-python")

    monkeypatch.setattr(subprocess, "run", failing_run)
    bridge = AdmetBridge(prefer_ml=True, python_executable="/fake/admet-python")
    cmpd = standardize_smiles("CC(=O)Nc1ccc(O)cc1", name="Acetaminophen")
    pred = bridge.predict(cmpd)
    assert pred.backend == "rdkit_fallback"
    assert "admet-ai fallback triggered" in pred.notes


def test_persistent_worker_reuses_single_popen_and_extracts_auxiliary_tdc(monkeypatch):
    import io

    monkeypatch.setattr(AdmetBridge, "_probe_external_admet_ai", staticmethod(lambda _: True))
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)

    aspirin = standardize_smiles("CC(=O)Oc1ccccc1C(=O)O", name="Aspirin")
    caffeine = standardize_smiles("Cn1cnc2c1c(=O)n(C)c(=O)n2C", name="Caffeine")
    spawn_count = 0

    class FakeStdin:
        def __init__(self, stdout_buf: io.StringIO) -> None:
            self._stdout = stdout_buf
            self.closed = False

        def write(self, data: str) -> int:
            payload = json.loads(data.strip())
            out = {}
            for smi in payload["smiles"]:
                out[smi] = {
                    "BBB_Martins": 0.90,
                    "HIA_Hou": 0.95,
                    "Bioavailability_Ma": 0.90,
                    "DILI": 0.50,
                    "PPBR_AZ": 40.0,
                    "VDss_Lombardo": 0.70,
                    "Solubility_AqSolDB": -2.1,
                    "hERG": 0.12,
                    "NR-AhR": 0.05,
                    "Clearance_Hepatocyte_AZ": 18.4,
                }
            pos = self._stdout.tell()
            self._stdout.seek(0, io.SEEK_END)
            self._stdout.write("Worker noise line\n")
            self._stdout.write(f"{ADMET_AI_JSON_PREFIX}{json.dumps(out)}\n")
            self._stdout.seek(pos)
            return len(data)

        def flush(self) -> None:
            pass

        def close(self) -> None:
            self.closed = True

    class FakePopen:
        def __init__(self, *args, **kwargs) -> None:
            nonlocal spawn_count
            spawn_count += 1
            self.stdout = io.StringIO()
            self.stdin = FakeStdin(self.stdout)
            self.stderr = io.StringIO()
            self.returncode = None

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            self.returncode = 0
            return 0

        def terminate(self):
            self.returncode = 0

        def kill(self):
            self.returncode = -9

    monkeypatch.setattr(subprocess, "Popen", FakePopen)

    with AdmetBridge(
        prefer_ml=True,
        python_executable="/fake/admet-python",
        persistent_worker=True,
    ) as bridge:
        p1 = bridge.predict(aspirin)
        p2 = bridge.predict(caffeine)

    assert spawn_count == 1
    assert p1.auxiliary_tdc_endpoints["Solubility_AqSolDB"] == -2.1
    assert p1.auxiliary_tdc_endpoints["hERG"] == 0.12
    assert p1.auxiliary_tdc_endpoints["NR-AhR"] == 0.05
    assert p2.auxiliary_tdc_endpoints["Clearance_Hepatocyte_AZ"] == 18.4
    assert bridge._worker_proc is None
