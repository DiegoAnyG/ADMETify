"""Unit and integration tests for basal vs. pathological physiological organ states."""

from __future__ import annotations

import json

import pytest

from core.admet_bridge import AdmetBridge
from core.mixture_engine import MixtureEngine
from core.physiology import PHYSIOLOGICAL_STATES, get_physiological_state


def test_physiological_state_validation_and_basal_identity():
    assert set(PHYSIOLOGICAL_STATES.keys()) == {
        "healthy_basal",
        "acute_inflammation",
        "hepatic_impairment",
        "renal_impairment",
    }
    with pytest.raises(ValueError):
        get_physiological_state("nonexistent_state")

    engine = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False))
    default_res = engine.evaluate([("Aspirin", "CC(=O)Oc1ccccc1C(=O)O")])
    basal_res = engine.evaluate(
        [("Aspirin", "CC(=O)Oc1ccccc1C(=O)O")],
        physiological_state="healthy_basal",
    )
    assert default_res["summary"]["physiological_state_id"] == "healthy_basal"
    assert {k: v["score"] for k, v in default_res["organs"].items()} == {
        k: v["score"] for k, v in basal_res["organs"].items()
    }


def test_acute_inflammation_elevates_valdecoxib_cardiorenal_risk_and_cyp3a4_conflict():
    engine = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False))
    valdecoxib = ("Valdecoxib", "Cc1onc(-c2ccccc2)c1-c1ccc(S(N)(=O)=O)cc1")

    basal = engine.evaluate([valdecoxib], physiological_state="healthy_basal")
    inflamed = engine.evaluate([valdecoxib], physiological_state="acute_inflammation")

    assert inflamed["organs"]["organ-kidney"]["score"] > basal["organs"]["organ-kidney"]["score"] + 0.15
    assert inflamed["organs"]["organ-heart"]["score"] > basal["organs"]["organ-heart"]["score"] + 0.20
    assert inflamed["organs"]["organ-heart"]["score"] > inflamed["organs"]["organ-lungs"]["score"]
    assert inflamed["organs"]["organ-kidney"]["score"] > inflamed["organs"]["organ-lungs"]["score"]

    keto = ("Ketoconazole", "CC(=O)N1CCN(CC1)c2ccc(OCC3COC(Cn4ccnc4)(O3)c5ccc(Cl)cc5Cl)cc2")
    mida = ("Midazolam", "Cc1ncc2n1-c3ccc(Cl)cc3C(=NC2)c4ccccc4F")
    mix_basal = engine.evaluate([keto, mida], physiological_state="healthy_basal")
    mix_infl_ab = engine.evaluate([keto, mida], physiological_state="acute_inflammation")
    mix_infl_ba = engine.evaluate([mida, keto], physiological_state="acute_inflammation")

    c_basal = next(
        c
        for c in mix_basal["organs"]["organ-liver"]["contributions"]
        if c["rule"] == "mixture_biotransformation_conflict" and c["enzyme"] == "CYP3A4"
    )
    c_infl = next(
        c
        for c in mix_infl_ab["organs"]["organ-liver"]["contributions"]
        if c["rule"] == "mixture_biotransformation_conflict" and c["enzyme"] == "CYP3A4"
    )
    assert c_infl["contribution"] > c_basal["contribution"]
    assert {k: v["score"] for k, v in mix_infl_ab["organs"].items()} == {
        k: v["score"] for k, v in mix_infl_ba["organs"].items()
    }


def test_hepatic_and_renal_impairment_scale_target_organ_vulnerability():
    engine = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False))

    apap = ("Acetaminophen", "CC(=O)Nc1ccc(O)cc1")
    bosentan = ("Bosentan", "COc1ccccc1Oc1c(NS(=O)(=O)c2ccc(C(C)(C)C)cc2)nc(-c2ncccn2)nc1OCCO")
    for cmpd in (apap, bosentan):
        r_basal = engine.evaluate([cmpd], physiological_state="healthy_basal")
        r_hep = engine.evaluate([cmpd], physiological_state="hepatic_impairment")
        assert r_hep["organs"]["organ-liver"]["score"] > r_basal["organs"]["organ-liver"]["score"]

    naproxen = ("Naproxen", "COc1ccc2cc([C@H](C)C(=O)O)ccc2c1")
    ramiprilat = (
        "Ramiprilat",
        "C[C@H](N[C@@H](CCc1ccccc1)C(=O)O)C(=O)N1[C@H]2CCC[C@H]2C[C@H]1C(=O)O",
    )
    r_ren_basal = engine.evaluate([naproxen, ramiprilat], physiological_state="healthy_basal")
    r_ren_ab = engine.evaluate([naproxen, ramiprilat], physiological_state="renal_impairment")
    r_ren_ba = engine.evaluate([ramiprilat, naproxen], physiological_state="renal_impairment")

    assert r_ren_ab["organs"]["organ-kidney"]["score"] > r_ren_basal["organs"]["organ-kidney"]["score"]
    assert {k: v["score"] for k, v in r_ren_ab["organs"].items()} == {
        k: v["score"] for k, v in r_ren_ba["organs"].items()
    }
    assert isinstance(json.dumps(r_ren_ab), str)


def test_negative_control_remains_zero_across_all_physiological_states():
    engine = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False))
    glucose = ("D-Glucose", "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O")
    for state_id in PHYSIOLOGICAL_STATES:
        res = engine.evaluate([glucose], physiological_state=state_id)
        assert res["summary"]["max_organ_score"] == 0.0, f"Expected 0.0 for {state_id}"
