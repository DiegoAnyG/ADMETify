"""Tests for 3-tier QSAR Applicability Domain, Brenk/PAINS/NIH filters, and new reactivity alerts."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from core.admet_bridge import ADMET_AI_JSON_PREFIX, AdmetBridge
from core.bioactivation import detect_bioactivation_alerts, detect_medicinal_chemistry_alerts
from core.chemistry import standardize_smiles
from core.mixture_engine import MixtureEngine
from core.qsar import ad_confidence_weight, classify_ad_confidence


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


def test_aromatic_noxide_bbb_perm_charge_and_quaternary_retention() -> None:
    bridge = AdmetBridge(prefer_ml=False)
    for name, smi in [
        ("Benzofuroxan", "[O-][n+]1onc2ccccc21"),
        ("5-Nitrobenzofuroxan", "O=[N+]([O-])c1ccc2no[n+]([O-])c2c1"),
        ("Pyridine_N_oxide", "[O-][n+]1ccccc1"),
    ]:
        std = standardize_smiles(smi, name=name)
        assert std.descriptors["permanent_charge_atoms"] == 0, name
        admet = bridge.predict(std)
        bbb = admet.access_factors["bbb_permeability"]
        assert bbb > 0.70, f"{name}: bbb={bbb}"

    for name, smi in [
        ("Neostigmine", "CN(C)C(=O)Oc1cccc([N+](C)(C)C)c1"),
        ("Pyridostigmine", "CN(C)C(=O)Oc1ccc[n+](C)c1"),
    ]:
        std = standardize_smiles(smi, name=name)
        assert std.descriptors["permanent_charge_atoms"] == 1, name
        admet = bridge.predict(std)
        bbb = admet.access_factors["bbb_permeability"]
        assert bbb < 0.25, f"{name}: bbb={bbb}"


def test_ad_confidence_weight_values_and_monotonicity() -> None:
    assert ad_confidence_weight(0.19, True) == 0.0
    assert ad_confidence_weight(0.60, False) == 0.0
    assert ad_confidence_weight(0.20, True) == 0.05
    assert ad_confidence_weight(0.325, True) == 0.2875
    assert ad_confidence_weight(0.45, True) == 1.0
    assert ad_confidence_weight(0.80, True) == 1.0
    w1 = ad_confidence_weight(0.22, True)
    w2 = ad_confidence_weight(0.30, True)
    w3 = ad_confidence_weight(0.40, True)
    assert w1 < w2 < w3


def test_borderline_ad_weighting_prevents_cox1_gi_domination() -> None:
    engine = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False))

    apap = engine.evaluate([("Acetaminophen", "CC(=O)Nc1ccc(O)cc1")])
    top_apap = max(apap["organs"].items(), key=lambda kv: kv[1]["score"])[0]
    assert top_apap == "organ-liver"

    ast = engine.evaluate(
        [("Astemizole", "COc1ccc(CCN2CCC(Nc3nc4ccccc4n3Cc3ccc(F)cc3)CC2)cc1")]
    )
    assert ast["organs"]["organ-heart"]["alert_level"] == "critical"
    gi_cox1 = next(
        c
        for c in ast["organs"]["organ-gi"]["contributions"]
        if c.get("enzyme") == "COX-1"
    )
    assert gi_cox1["ad_confidence_tier"] == "borderline_extrapolation"
    assert gi_cox1["ad_confidence_weight"] < 0.55
    assert gi_cox1["contribution"] < 0.45

    bfx = engine.evaluate([("Benzofuroxan", "[O-][n+]1onc2ccccc21")])
    top_bfx = max(bfx["organs"].items(), key=lambda kv: kv[1]["score"])[0]
    assert top_bfx == "organ-liver"


def test_ich_s7b_herg_prioritizes_heart_over_gi() -> None:
    engine = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False))
    for name, smi in [
        ("Astemizole", "COc1ccc(CCN2CCC(Nc3nc4ccccc4n3Cc3ccc(F)cc3)CC2)cc1"),
        ("Terfenadine", "CC(C)(C)c1ccc(C(O)CCCN2CCC(C(O)(c3ccccc3)c3ccccc3)CC2)cc1"),
    ]:
        res = engine.evaluate([(name, smi)])
        assert res["organs"]["organ-heart"]["alert_level"] == "critical"
        assert res["organs"]["organ-heart"]["score"] > res["organs"]["organ-gi"]["score"], name
        assert res["summary"]["highest_risk_organ"] == "organ-heart", name


def test_covalent_op_oxon_ache_rule_and_specificity() -> None:
    engine = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False))

    mpx = engine.evaluate([("Methyl_paraoxon", "COP(=O)(OC)Oc1ccc([N+](=O)[O-])cc1")])
    ache_hits = [
        h
        for h in mpx["compound_hits"]
        if h["enzyme"] == "AChE" and h["action"] == "inhibitor"
    ]
    assert ache_hits and ache_hits[0]["source_method"] == "covalent_warhead_smarts"
    assert ache_hits[0]["affinity_score"] >= 0.85
    assert mpx["summary"]["highest_risk_organ"] == "organ-brain"

    neo = engine.evaluate([("Neostigmine", "CN(C)C(=O)Oc1cccc([N+](C)(C)C)c1")])
    assert mpx["organs"]["organ-brain"]["score"] > neo["organs"]["organ-brain"]["score"]

    # Parent P=S Parathion must not trigger the P=O oxon rule without Phase I metabolism.
    par = engine.evaluate(
        [("Parathion", "CCOP(=S)(OCC)Oc1ccc([N+](=O)[O-])cc1")],
        simulate_metabolites=False,
    )
    assert not any(
        h.get("source_method") == "covalent_warhead_smarts"
        for h in par["compound_hits"]
    )

    # Endogenous phosphomonoester (AMP) must not trigger OP-oxon AChE rule.
    amp = engine.evaluate(
        [("AMP", "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)O)[C@@H](O)[C@H]1O")]
    )
    assert not any(
        h["enzyme"] == "AChE" and h.get("source_method") == "covalent_warhead_smarts"
        for h in amp["compound_hits"]
    )


def test_cox1_and_ace_clinical_organ_relevance_weights() -> None:
    engine = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False))
    nap = engine.evaluate([("S-Naproxen", "COc1ccc2cc([C@H](C)C(=O)O)ccc2c1")])
    assert nap["organs"]["organ-gi"]["score"] > nap["organs"]["organ-lungs"]["score"] + 0.25
    assert nap["organs"]["organ-gi"]["score"] > nap["organs"]["organ-brain"]["score"] + 0.25

    lis = engine.evaluate(
        [("Lisinopril", "NCCCC[C@H](N[C@@H](CCc1ccccc1)C(=O)O)C(=O)N1CCC[C@H]1C(=O)O")]
    )
    assert lis["organs"]["organ-kidney"]["score"] > lis["organs"]["organ-gi"]["score"] + 0.25


def test_mixture_ad_gating_suppresses_spurious_ddis_while_preserving_true_ddis() -> None:
    engine = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False))

    # 3-drug OTC cold regimen with borderline COX-1/MAO-A extrapolations (adW < 0.25)
    cold = engine.evaluate(
        [
            {
                "name": "Clorfenamina",
                "smiles": "CN(C)CCC(C1=CC=C(C=C1)Cl)C2=CC=CC=N2",
                "dose_mg": 2.0,
                "route": "oral",
            },
            {
                "name": "Paracetamol",
                "smiles": "CC(=O)NC1=CC=C(C=C1)O",
                "dose_mg": 325.0,
                "route": "oral",
            },
            {
                "name": "Fenilefrina",
                "smiles": "CNC[C@@H](C1=CC(=CC=C1)O)O",
                "dose_mg": 5.0,
                "route": "oral",
            },
        ]
    )
    assert cold["mixture_interactions"] == []
    # Moderate GI (M3 anticholinergic) and moderate Brain (H1 first-gen antihistamine sedation)
    assert cold["organs"]["organ-gi"]["score"] < 0.50
    assert cold["organs"]["organ-brain"]["alert_level"] in ("low", "moderate")
    assert cold["organs"]["organ-liver"]["score"] < 0.65
    for oid in ("organ-lungs", "organ-kidney", "organ-heart"):
        assert cold["organs"][oid]["alert_level"] == "low"

    # True high-confidence FDA DDIs and shared-pathway toxicity remain active
    keto_mida = engine.evaluate(
        [
            ("Ketoconazole", "CC(=O)N1CCN(c2ccc(OCC3COC(Cn4ccnc4)(c4ccc(Cl)cc4Cl)O3)cc2)CC1"),
            ("Midazolam", "Cc1ncc2n1-c1ccc(Cl)cc1C(c1ccccc1F)=NC2"),
        ]
    )
    assert any(
        m["type"] == "biotransformation_conflict" and m["enzyme"] == "CYP3A4"
        for m in keto_mida["mixture_interactions"]
    )

    fluv_theo = engine.evaluate(
        [
            ("Fluvoxamine", "COCCCC/C(=N\\OCCN)c1ccc(C(F)(F)F)cc1"),
            ("Theophylline", "Cn1c2nc[nH]c2c(=O)n(C)c1=O"),
        ]
    )
    assert any(
        m["type"] == "biotransformation_conflict" and m["enzyme"] == "CYP1A2"
        for m in fluv_theo["mixture_interactions"]
    )

    asa_indo = engine.evaluate(
        [
            ("Aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
            ("Indomethacin", "COc1ccc2c(c1)c(CC(=O)O)c(C)n2C(=O)c1ccc(Cl)cc1"),
        ]
    )
    assert any(
        m["type"] == "shared_pathway_accumulation" and m["enzyme"] == "COX-1"
        for m in asa_indo["mixture_interactions"]
    )
