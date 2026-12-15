"""Tests for static IVIVE exposure estimation and route scaling (oral vs IV)."""

from __future__ import annotations

import pytest

from core.admet_bridge import AdmetBridge
from core.chemistry import standardize_smiles
from core.ivive import estimate_ivive_exposure, normalize_route
from core.mixture_engine import MixtureEngine


def test_normalize_route_variants_and_invalid() -> None:
    assert normalize_route(None) == "oral"
    assert normalize_route("PO") == "oral"
    assert normalize_route("iv") == "iv"
    assert normalize_route("Intravenous") == "iv"
    with pytest.raises(ValueError, match="Unsupported administration route"):
        normalize_route("subcutaneous")


def test_dose_none_preserves_exact_neutral_baseline() -> None:
    engine = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False))
    base = engine.evaluate(["CC(=O)Nc1ccc(O)cc1"])
    explicit_none = engine.evaluate(["CC(=O)Nc1ccc(O)cc1"], default_dose_mg=None, default_route="iv")
    assert base["dosing_applied"] is False
    assert base["organs"]["organ-liver"]["score"] == explicit_none["organs"]["organ-liver"]["score"]
    exp = base["compounds"][0]["ivive_exposure"]
    assert exp["dose_mg"] is None
    assert all(scale == 1.0 for scale in exp["organ_scales"].values())


def test_oral_vs_iv_exposure_physics() -> None:
    bridge = AdmetBridge(prefer_ml=False)
    # Lipophilic moderate-F drug: Terfenadine
    cmpd = standardize_smiles("CC(C)(C)c1ccc(C(O)CCCN2CCC(C(O)(c3ccccc3)c3ccccc3)CC2)cc1", name="Terfenadine")
    admet = bridge.predict(cmpd)

    oral = estimate_ivive_exposure(cmpd, admet, dose_mg=120.0, route="oral")
    iv = estimate_ivive_exposure(cmpd, admet, dose_mg=120.0, route="iv")

    assert iv.oral_bioavailability_f == 1.0
    assert oral.oral_bioavailability_f < 1.0
    # IV delivers full systemic bioavailability vs oral first-pass loss
    assert iv.systemic_cmax_unbound_uM > oral.systemic_cmax_unbound_uM
    assert iv.systemic_scale > oral.systemic_scale
    # Oral dosing produces portal first-pass spike above systemic Cmax,u and higher GI lumen scale
    assert oral.hepatic_portal_inlet_uM > oral.systemic_cmax_unbound_uM
    assert oral.gi_scale > iv.gi_scale


def test_high_dose_vs_low_dose_and_pathological_clearance() -> None:
    engine = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False))
    apap = [("Acetaminophen", "CC(=O)Nc1ccc(O)cc1")]
    low = engine.evaluate(apap, default_dose_mg=5.0, default_route="oral")
    high = engine.evaluate(apap, default_dose_mg=1000.0, default_route="oral")
    assert high["organs"]["organ-liver"]["score"] > low["organs"]["organ-liver"]["score"]

    healthy = engine.evaluate(apap, default_dose_mg=500.0, default_route="oral", physiological_state="healthy_basal")
    hepatic = engine.evaluate(apap, default_dose_mg=500.0, default_route="oral", physiological_state="hepatic_impairment")
    h_exp = healthy["compounds"][0]["ivive_exposure"]
    imp_exp = hepatic["compounds"][0]["ivive_exposure"]
    assert imp_exp["systemic_cmax_unbound_uM"] > h_exp["systemic_cmax_unbound_uM"]


def test_per_compound_dict_dosing_survives_invalid_and_ood_filtering() -> None:
    engine = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False))
    res = engine.evaluate(
        [
            "not_a_smiles",
            {"name": "Cisplatin_OOD", "smiles": "N.N.[Cl-].[Cl-].[Pt+2]", "dose_mg": 50.0, "route": "iv"},
            {"name": "Acetaminophen_IV", "smiles": "CC(=O)Nc1ccc(O)cc1", "dose_mg": 500.0, "route": "iv"},
        ],
        default_route="oral",
    )
    assert res["in_domain_count"] == 1
    assert res["dosing_applied"] is True
    cmpd_out = res["compounds"][0]
    assert cmpd_out["name"] == "Acetaminophen_IV"
    assert cmpd_out["ivive_exposure"]["route"] == "iv"
    assert cmpd_out["ivive_exposure"]["dose_mg"] == 500.0


def test_invalid_dose_raises_value_error() -> None:
    engine = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False))
    with pytest.raises(ValueError, match="positive"):
        engine.evaluate(["CC(=O)Nc1ccc(O)cc1"], default_dose_mg=0.0)


def test_organic_acid_ph74_plasma_binding_and_bbb_reduction() -> None:
    bridge = AdmetBridge(prefer_ml=False)
    naproxen = standardize_smiles("COc1ccc2cc([C@H](C)C(=O)O)ccc2c1", name="S-Naproxen")
    ibuprofen = standardize_smiles("CC(C)Cc1ccc(C(C)C(=O)O)cc1", name="Ibuprofen")
    apap = standardize_smiles("CC(=O)Nc1ccc(O)cc1", name="Acetaminophen")

    assert naproxen.descriptors["acidic_groups"] == 1
    assert ibuprofen.descriptors["acidic_groups"] == 1
    assert apap.descriptors["acidic_groups"] == 0

    for cmpd in (naproxen, ibuprofen):
        pred = bridge.predict(cmpd)
        assert pred.pk_properties["fraction_unbound_plasma"] < 0.15
        assert pred.pk_properties["vdss_l_per_kg"] < 0.65
        assert pred.access_factors["bbb_permeability"] < 0.65
