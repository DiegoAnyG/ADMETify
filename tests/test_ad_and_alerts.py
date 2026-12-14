"""Tests for 3-tier QSAR Applicability Domain, Brenk/PAINS/NIH filters, and new reactivity alerts."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from core.admet_bridge import ADMET_AI_JSON_PREFIX, AdmetBridge
from core.bioactivation import detect_bioactivation_alerts, detect_medicinal_chemistry_alerts
from core.chemistry import standardize_smiles
from core.mixture_engine import MixtureEngine
from core.qsar import classify_ad_confidence


def test_classify_ad_confidence_three_tiers() -> None:
    assert classify_ad_confidence(0.65, True) == "high_confidence"
    assert classify_ad_confidence(0.45, True) == "high_confidence"
    assert classify_ad_confidence(0.28, True) == "borderline_extrapolation"
    assert classify_ad_confidence(0.20, True) == "borderline_extrapolation"
    assert classify_ad_confidence(0.19, True) == "out_of_domain"
    assert classify_ad_confidence(0.80, False) == "out_of_domain"


def test_benzofuroxans_and_nitroheteroarenes_trigger_alerts_and_borderline_ad() -> None:
    engine = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False))
    cases = [
        ("Benzofuroxan", "[O-][n+]1onc2ccccc21", "furoxan_benzofuroxan", "N_oxide", "borderline_extrapolation"),
        ("5-Methylbenzofuroxan", "Cc1ccc2no[n+]([O-])c2c1", "furoxan_benzofuroxan", "N_oxide", "borderline_extrapolation"),
        ("5-Nitrobenzofuroxan", "O=[N+]([O-])c1ccc2no[n+]([O-])c2c1", "furoxan_benzofuroxan", "N_oxide", "borderline_extrapolation"),
        (
            "Nitrofurantoin",
            "O=C1CN(/N=C/c2ccc([N+](=O)[O-])o2)C(=O)N1",
            "nitrofuran_nitroheteroarene",
            "nitro_group",
            "high_confidence",
        ),
    ]
    for name, smi, expected_bio, expected_brenk, expected_tier in cases:
        res = engine.evaluate([(name, smi)])
        cmpd = res["compounds"][0]
        bio_ids = {a["alert_id"] for a in cmpd["bioactivation_alerts"]}
        medchem_desc = {a["description"] for a in cmpd["medicinal_chemistry_alerts"]}
        assert expected_bio in bio_ids, f"Missing {expected_bio!r} for {name}"
        assert any(expected_brenk in d for d in medchem_desc), f"Missing {expected_brenk!r} for {name}"
        assert cmpd["model_ad_summary"]["overall_tier"] == expected_tier
        assert res["organs"]["organ-liver"]["score"] > 0.25
        if expected_tier != "high_confidence":
            assert res["model_ad_warnings"]


def test_negative_controls_and_chembl_inactives_have_zero_new_bioactivation_fp() -> None:
    root = Path(__file__).resolve().parent.parent
    cc = json.loads((root / "benchmarks" / "clinical_controls.json").read_text(encoding="utf-8"))
    for neg in cc["negative_controls"]:
        std = standardize_smiles(neg["smiles"], name=neg["name"])
        assert detect_bioactivation_alerts(std) == []

    # Verify RDKit FilterCatalog medchem audit still avoids flagging Urea / Glucose / Glycine
    for benign in ("D-Glucose", "Glycine", "Urea"):
        row = next(x for x in cc["negative_controls"] if x["name"] == benign)
        assert detect_medicinal_chemistry_alerts(standardize_smiles(row["smiles"])) == []


def test_admet_ai_toxicity_discordance_warning(monkeypatch) -> None:
    monkeypatch.setattr(AdmetBridge, "_probe_external_admet_ai", staticmethod(lambda _: True))
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)

    bfx_smi = "[O-][n+]1onc2ccccc21"
    fake_payload = {
        bfx_smi: {
            "BBB_Martins": 0.90,
            "HIA_Hou": 0.95,
            "Bioavailability_Ma": 0.85,
            "DILI": 0.70,
            "PPBR_AZ": 60.0,
            "VDss_Lombardo": 0.9,
            "AMES": 0.955,
            "ClinTox": 0.126,
            "LD50_Zhu": 2.096,
            "SR-ARE": 0.567,
        }
    }

    def fake_run(cmd, input=None, capture_output=True, text=True, timeout=600, check=True):
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=f"{ADMET_AI_JSON_PREFIX}{json.dumps(fake_payload)}\n",
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    engine = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=True, python_executable="/fake/admet"))
    res = engine.evaluate([("Benzofuroxan", bfx_smi)])
    tox = res["compounds"][0]["admet"]["toxicity_endpoints"]
    assert tox["ames"] == 0.955
    assert tox["clintox"] == 0.126
    assert any("ML toxicity discordance" in w for w in res["model_ad_warnings"])
