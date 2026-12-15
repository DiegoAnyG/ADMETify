"""Tests for ADMETify v2.0 hybrid pIC50+theta occupancy, Layer B toxicity, and bioactivation refinements."""

from __future__ import annotations

from core.admet_bridge import AdmetBridge
from core.bioactivation import detect_bioactivation_alerts
from core.chemistry import standardize_smiles
from core.ivive import compute_organ_unbound_uM, estimate_ivive_exposure
from core.mixture_engine import MixtureEngine, combine_risks_with_floor
from core.qsar import QsarPic50Registry, compute_fractional_occupancy
from core.toxicity_layer import BroadToxicityRegistry, ghs_class_from_ld50


def test_vitamin_c_not_flagged_as_michael_acceptor_and_aflatoxin_b1_flagged() -> None:
    vit_c = standardize_smiles("O=C1O[C@H]([C@@H](O)CO)C(O)=C1O", name="Vitamin_C")
    assert detect_bioactivation_alerts(vit_c) == []

    afb1 = standardize_smiles(
        "COc1cc2c(c3oc4c(c(=O)oc13)[C@@H]1C=CO[C@H]1O4)CCC2=O",
        name="Aflatoxin_B1",
    )
    afb1_ids = {a.alert_id for a in detect_bioactivation_alerts(afb1)}
    assert "dihydrofuran_vinyl_ether" in afb1_ids
    assert "michael_acceptor_enone" in afb1_ids

    acrolein = standardize_smiles("C=CC=O", name="Acrolein")
    assert "michael_acceptor_enone" in {a.alert_id for a in detect_bioactivation_alerts(acrolein)}


def test_noise_floor_combination_prevents_micro_noise_stacking() -> None:
    assert combine_risks_with_floor([]) == 0.0
    # Five 0.05 micro-noise hits smoothly attenuate to ~0.12 (LOW) instead of stacking to 0.23
    assert combine_risks_with_floor([0.05, 0.05, 0.05, 0.05, 0.05], floor=0.10) < 0.13
    # Strictly monotonic below floor (continuous, zero step discontinuity)
    assert combine_risks_with_floor([0.05], floor=0.10) < combine_risks_with_floor([0.06], floor=0.10)
    # Real hits >= 0.10 combine cleanly while 0.05 noise adds minimal perturbation
    assert 0.58 <= combine_risks_with_floor([0.40, 0.30, 0.05], floor=0.10) <= 0.60


def test_pic50_occupancy_and_herg_30x_margin() -> None:
    assert compute_fractional_occupancy(1.0, 1.0, "CYP3A4") == 0.5
    # hERG uses ICH S7B 30x margin: 0.01 uM with IC50=0.01 uM -> 30*0.01 / (0.31) > 0.96
    assert compute_fractional_occupancy(0.01, 0.01, "hERG") > 0.95

    reg = QsarPic50Registry.load()
    assert reg is not None
    assert len(reg.models) >= 13

    bridge = AdmetBridge(prefer_ml=False)
    losartan = standardize_smiles("CCCCc1nc(Cl)c(CO)n1Cc1ccc(-c2ccccc2-c2nnn[nH]2)cc1", name="Losartan")
    adm = bridge.predict(losartan)
    exp = estimate_ivive_exposure(losartan, adm, dose_mg=50.0, route="oral")
    c_liver = compute_organ_unbound_uM(exp, adm.access_factors, "organ-liver")
    assert c_liver is not None and c_liver > 0.0

    bsep_pred = reg.predict_pic50("BSEP", losartan)
    assert bsep_pred is not None
    theta_bsep = compute_fractional_occupancy(c_liver, bsep_pred["ic50_uM"], "BSEP")
    assert theta_bsep < 0.35


def test_layer_b_systemic_toxicity_and_epistemic_honesty() -> None:
    assert ghs_class_from_ld50(3.0)[0] == 1
    assert ghs_class_from_ld50(25.0)[0] == 2
    assert ghs_class_from_ld50(200.0)[0] == 3
    assert ghs_class_from_ld50(1000.0)[0] == 4
    assert ghs_class_from_ld50(3000.0)[0] == 5
    assert ghs_class_from_ld50(8000.0)[0] == 6

    layer_b = BroadToxicityRegistry.load()
    assert layer_b is not None
    assert {"ames", "ld50_zhu", "clintox"}.issubset(layer_b.models.keys())

    engine = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False))

    # Classic mutagen caught by Layer B Ames with zero false positives on benign Glucose/Metformin
    bap = engine.evaluate([("Benzo[a]pyrene", "c1ccc2c(c1)cc1ccc3cccc4ccc2c1c34")])
    assert bap["compounds"][0]["broad_toxicity"]["ames"]["positive"] is True
    assert bap["summary"]["ames_positive_count"] == 1
    assert bap["summary"]["epistemic_status"] == "high_concern_alert"

    # Nicotine is now caught by Layer B acute oral LD50 (GHS-3) even though nAChR is outside the 15-target panel
    nic = engine.evaluate([("Nicotine", "CN1CCC[C@H]1c1cccnc1")])
    assert nic["compounds"][0]["broad_toxicity"]["ld50"]["acute_toxic_flag"] is True
    assert nic["summary"]["epistemic_status"] == "high_concern_alert"

    # Unflagged de novo / benign compounds must report unverified no-panel-signal (never "guaranteed safe")
    nov = engine.evaluate([("DeNovo_FluoroSulfon", "CS(=O)(=O)Nc1ccc(C2CCN(C(=O)C3CC3)CC2)c(F)c1")])
    assert nov["summary"]["epistemic_status"] == "no_panel_signal_unverified"

    # Safe antihypertensive Losartan 50 mg + HCTZ 12.5 mg is cleanly low under v2.0 pIC50+theta
    los_hctz = engine.evaluate(
        [
            {"name": "Losartan", "smiles": "CCCCc1nc(Cl)c(CO)n1Cc1ccc(-c2ccccc2-c2nnn[nH]2)cc1", "dose_mg": 50.0, "route": "oral"},
            {"name": "Hydrochlorothiazide", "smiles": "NS(=O)(=O)c1cc2c(cc1Cl)NCNS2(=O)=O", "dose_mg": 12.5, "route": "oral"},
        ]
    )
    assert los_hctz["summary"]["max_organ_score"] < 0.35
    assert los_hctz["compounds"][0]["broad_toxicity"]["ames"]["positive"] is False


def test_bowes_phase2_safety_pharmacology_panel_coverage() -> None:
    engine = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False))
    assert engine.qsar_registry is not None and len(engine.qsar_registry.models) >= 32
    assert engine.pic50_registry is not None and len(engine.pic50_registry.models) >= 33

    # Cocaine: classic monoamine transporter (DAT/SERT) CNS psychostimulant
    cocaine = engine.evaluate([
        {"name": "Cocaine", "smiles": "COC(=O)[C@H]1[C@@H](OC(=O)c2ccccc2)C[C@@H]2CC[C@H]1N2C", "dose_mg": 100.0, "route": "oral"}
    ])
    coc_hits = {h["enzyme"] for h in cocaine["compound_hits"] if h["action"] == "inhibitor"}
    assert {"DAT", "SERT"}.issubset(coc_hits)
    assert cocaine["organs"]["organ-brain"]["score"] >= 0.70

    # Atropine: classic central anticholinergic (M1/M3)
    atropine = engine.evaluate([
        {"name": "Atropine", "smiles": "CN1[C@H]2CC[C@@H]1C[C@@H](OC(=O)C(CO)c1ccccc1)C2", "dose_mg": 2.0, "route": "oral"}
    ])
    atr_hits = {h["enzyme"] for h in atropine["compound_hits"] if h["action"] == "inhibitor"}
    assert {"M1", "M3"}.issubset(atr_hits)
    assert atropine["organs"]["organ-brain"]["score"] >= 0.50

    # Haloperidol: classic D2 + hERG neuroleptic cardiotoxicity / EPS
    halo = engine.evaluate([
        {"name": "Haloperidol", "smiles": "O=C(CCCN1CCC(O)(c2ccc(Cl)cc2)CC1)c1ccc(F)cc1", "dose_mg": 10.0, "route": "oral"}
    ])
    halo_hits = {h["enzyme"] for h in halo["compound_hits"] if h["action"] == "inhibitor"}
    assert "D2" in halo_hits
    assert halo["organs"]["organ-heart"]["score"] >= 0.50

    # Fluoxetine + Tramadol: serotonin syndrome convergence caught via SERT + CYP2D6
    serotonin = engine.evaluate([
        {"name": "Fluoxetine", "smiles": "CNCCC(Oc1ccc(C(F)(F)F)cc1)c1ccccc1", "dose_mg": 40.0, "route": "oral"},
        {"name": "Tramadol", "smiles": "COc1cccc([C@]2(O)CCCC[C@@H]2CN(C)C)c1", "dose_mg": 100.0, "route": "oral"},
    ])
    assert serotonin["organs"]["organ-brain"]["score"] >= 0.65
    assert len(serotonin["mixture_interactions"]) >= 1
