"""Unit and integration tests for rule-based Phase I metabolism simulation."""

import json

import pytest

from core.admet_bridge import AdmetBridge
from core.chemistry import standardize_smiles
from core.metabolism import (
    MAX_PHASE2_ATTENUATION,
    PHASE1_RULES,
    PHASE2_RULES,
    assess_phase2_conjugation,
    simulate_phase1_metabolites,
)
from core.mixture_engine import MixtureEngine


def test_phase1_rules_compile_cleanly_and_cover_core_pathways():
    rule_ids = {rule.rule_id for rule in PHASE1_RULES}
    assert {
        "ester_hydrolysis",
        "oxidative_desulfuration",
        "primary_alcohol_oxidation",
        "aromatic_o_dealkylation",
        "n_dealkylation_tertiary",
        "para_aminophenol_to_quinoneimine",
        "amide_hydrolysis",
        "alkene_epoxidation",
    }.issubset(rule_ids)


@pytest.mark.parametrize(
    ("name", "parent_smiles", "expected_rule", "expected_product_smiles"),
    [
        ("Ethanol", "CCO", "primary_alcohol_oxidation", "CC=O"),
        ("Allyl alcohol", "C=CCO", "primary_alcohol_oxidation", "C=CC=O"),
        ("Ethylene glycol", "OCCO", "primary_alcohol_oxidation", "O=CCO"),
        (
            "Parathion",
            "CCOP(=S)(OCC)Oc1ccc([N+](=O)[O-])cc1",
            "oxidative_desulfuration",
            "CCOP(=O)(OCC)Oc1ccc([N+](=O)[O-])cc1",
        ),
        ("Phenacetin", "CCOc1ccc(NC(C)=O)cc1", "aromatic_o_dealkylation", "CC(=O)Nc1ccc(O)cc1"),
        (
            "Acetaminophen",
            "CC(=O)Nc1ccc(O)cc1",
            "para_aminophenol_to_quinoneimine",
            "CC(=O)N=C1C=CC(=O)C=C1",
        ),
        (
            "Ramipril",
            "CCOC(=O)[C@H](CCc1ccccc1)N[C@@H](C)C(=O)N1[C@H](C(=O)O)C[C@@H]2CCC[C@@H]21",
            "ester_hydrolysis",
            "C[C@H](N[C@@H](CCc1ccccc1)C(=O)O)C(=O)N1[C@H](C(=O)O)C[C@@H]2CCC[C@@H]21",
        ),
        ("Aspirin", "CC(=O)Oc1ccccc1C(=O)O", "ester_hydrolysis", "O=C(O)c1ccccc1O"),
        (
            "Codeine",
            "COc1ccc2c3c1O[C@H]1[C@@H](O)C=C[C@H]4[C@@H](C2)N(C)CC[C@]314",
            "aromatic_o_dealkylation",
            "CN1CC[C@]23c4c5ccc(O)c4O[C@H]2[C@@H](O)C=C[C@H]3[C@H]1C5",
        ),
        (
            "Diazepam",
            "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21",
            "n_dealkylation_tertiary",
            "O=C1CN=C(c2ccccc2)c2cc(Cl)ccc2N1",
        ),
    ],
)
def test_textbook_phase1_metabolites_generated(
    name: str,
    parent_smiles: str,
    expected_rule: str,
    expected_product_smiles: str,
):
    parent = standardize_smiles(parent_smiles, name=name)
    expected_canon = standardize_smiles(expected_product_smiles).canonical_smiles
    mets = simulate_phase1_metabolites(parent, max_generations=1, max_metabolites=6)

    assert any(
        m.rule_id == expected_rule and m.canonical_smiles == expected_canon for m in mets
    ), f"Expected ({expected_rule}, {expected_canon}) in {[(m.rule_id, m.canonical_smiles) for m in mets]}"


def test_negative_controls_and_out_of_domain_yield_zero_metabolites():
    for name, smiles in [
        ("D-Glucose", "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O"),
        ("Glycine", "NCC(=O)O"),
        ("D-Mannitol", "OC[C@@H](O)[C@@H](O)[C@H](O)[C@H](O)CO"),
        ("Sucrose", "OC[C@H]1O[C@](CO)(O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@@H](O)[C@H]1O"),
        ("Urea", "NC(N)=O"),
        ("Dimethylmercury", "C[Hg]C"),
    ]:
        cmpd = standardize_smiles(smiles, name=name)
        assert simulate_phase1_metabolites(cmpd) == [], f"Unexpected metabolites for {name}"


def test_two_generation_cascade_phenacetin_to_napqi():
    phenacetin = standardize_smiles("CCOc1ccc(NC(C)=O)cc1", name="Phenacetin")
    mets = simulate_phase1_metabolites(
        phenacetin,
        max_generations=2,
        max_metabolites=10,
        min_probability=0.10,
    )
    napqi_canon = standardize_smiles("CC(=O)N=C1C=CC(=O)C=C1").canonical_smiles
    matches = [m for m in mets if m.canonical_smiles == napqi_canon]
    assert len(matches) == 1
    assert matches[0].generation == 2
    assert matches[0].pathway == ("aromatic_o_dealkylation", "para_aminophenol_to_quinoneimine")


def test_mixture_engine_phase1_activation_and_ablation():
    engine = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False))

    # Ethanol -> Acetaldehyde bioactivation
    eth_off = engine.evaluate([("Ethanol", "CCO")], simulate_metabolites=False)
    eth_on = engine.evaluate([("Ethanol", "CCO")], simulate_metabolites=True)
    assert eth_off["organs"]["organ-liver"]["score"] == 0.0
    assert eth_on["organs"]["organ-liver"]["score"] >= 0.14
    assert eth_on["summary"]["highest_risk_organ"] == "organ-liver"
    assert eth_on["is_mixture"] is False
    assert eth_on["summary"]["simulated_metabolite_count"] >= 1
    assert eth_on["summary"]["metabolite_bioactivation_count"] >= 1
    assert any(
        m["canonical_smiles"] == "CC=O"
        and "reactive_aldehyde" in m.get("new_bioactivation_alert_ids", [])
        for m in eth_on["metabolites"]
    )

    # Allyl alcohol -> Acrolein bioactivation
    allyl_off = engine.evaluate([("Allyl alcohol", "C=CCO")], simulate_metabolites=False)
    allyl_on = engine.evaluate([("Allyl alcohol", "C=CCO")], simulate_metabolites=True)
    assert allyl_off["organs"]["organ-liver"]["score"] == 0.0
    assert allyl_on["organs"]["organ-liver"]["score"] > 0.25

    # Parathion -> Paraoxon AChE activation
    par_smiles = "CCOP(=S)(OCC)Oc1ccc([N+](=O)[O-])cc1"
    par_off = engine.evaluate([("Parathion", par_smiles)], simulate_metabolites=False)
    par_on = engine.evaluate([("Parathion", par_smiles)], simulate_metabolites=True)
    assert not any(h["enzyme"] == "AChE" for h in par_off["compound_hits"])
    assert par_on["organs"]["organ-brain"]["score"] > par_off["organs"]["organ-brain"]["score"] + 0.15
    assert any(
        h["enzyme"] == "AChE" and h["action"] == "inhibitor" and h["is_novel_activation"]
        for h in par_on["metabolite_hits"]
    )


def test_simulate_phase1_metabolites_input_validation():
    ethanol = standardize_smiles("CCO", name="Ethanol")
    with pytest.raises(ValueError):
        simulate_phase1_metabolites(ethanol, max_generations=0)
    with pytest.raises(ValueError):
        simulate_phase1_metabolites(ethanol, max_generations=3)
    with pytest.raises(ValueError):
        simulate_phase1_metabolites(ethanol, max_metabolites=0)


def test_mixture_with_phase1_metabolites_is_order_independent_json_safe_and_adme_gated():
    engine = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False))
    par_smiles = "CCOP(=S)(OCC)Oc1ccc([N+](=O)[O-])cc1"

    res_ab = engine.evaluate(
        [("Ethanol", "CCO"), ("Parathion", par_smiles)],
        simulate_metabolites=True,
    )
    res_ba = engine.evaluate(
        [("Parathion", par_smiles), ("Ethanol", "CCO")],
        simulate_metabolites=True,
    )

    scores_ab = {oid: data["score"] for oid, data in res_ab["organs"].items()}
    scores_ba = {oid: data["score"] for oid, data in res_ba["organs"].items()}
    assert scores_ab == scores_ba
    assert isinstance(json.dumps(res_ab), str)

    eth_gated = engine.evaluate(
        [("Ethanol", "CCO")],
        use_adme_gates=True,
        simulate_metabolites=True,
    )
    eth_ungated = engine.evaluate(
        [("Ethanol", "CCO")],
        use_adme_gates=False,
        simulate_metabolites=True,
    )
    assert eth_ungated["organs"]["organ-liver"]["score"] == pytest.approx(0.35 * 0.55, abs=1e-4)
    assert eth_ungated["organs"]["organ-liver"]["score"] > eth_gated["organs"]["organ-liver"]["score"]


def test_phase2_conjugation_pathways_and_detoxification_balance():
    assert len(PHASE2_RULES) == 6
    apap = standardize_smiles("CC(=O)Nc1ccc(O)cc1", name="Acetaminophen")
    napqi = standardize_smiles("CC(=O)N=C1C=CC(=O)C=C1", name="NAPQI")
    acetaldehyde = standardize_smiles("CC=O", name="Acetaldehyde")
    glucose = standardize_smiles("OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O", name="D-Glucose")

    p2_apap = assess_phase2_conjugation(apap)
    assert "phenol_o_glucuronidation" in [r.rule_id for r in p2_apap.matched_rules]
    assert "phenol_o_sulfation" in [r.rule_id for r in p2_apap.matched_rules]
    assert 0.65 <= p2_apap.retention_factor < 1.0
    assert p2_apap.capped_detoxification_capacity <= MAX_PHASE2_ATTENUATION

    p2_napqi = assess_phase2_conjugation(napqi)
    assert "gsh_electrophile_trapping" in [r.rule_id for r in p2_napqi.matched_rules]
    assert p2_napqi.retention_factor == pytest.approx(0.85, abs=1e-4)

    p2_acetaldehyde = assess_phase2_conjugation(acetaldehyde)
    assert p2_acetaldehyde.matched_rules == ()
    assert p2_acetaldehyde.retention_factor == 1.0

    p2_glucose = assess_phase2_conjugation(glucose)
    assert p2_glucose.matched_rules == ()
    assert p2_glucose.retention_factor == 1.0

    engine = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False))
    allyl_p2_on = engine.evaluate([("Allyl alcohol", "C=CCO")], simulate_phase2=True)
    allyl_p2_off = engine.evaluate([("Allyl alcohol", "C=CCO")], simulate_phase2=False)
    assert 0.25 < allyl_p2_on["organs"]["organ-liver"]["score"] < allyl_p2_off["organs"]["organ-liver"]["score"]


def test_metabolite_mediated_mixture_ddis_and_order_independence():
    engine = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False))

    # 1. Isoniazid (CYP2E1 inducer) + Ethanol (-> Acetaldehyde via CYP2E1)
    r_ie = engine.evaluate([("Isoniazid", "NNC(=O)c1ccncc1"), ("Ethanol", "CCO")])
    r_ei = engine.evaluate([("Ethanol", "CCO"), ("Isoniazid", "NNC(=O)c1ccncc1")])
    r_ie_no_met = engine.evaluate(
        [("Isoniazid", "NNC(=O)c1ccncc1"), ("Ethanol", "CCO")],
        simulate_metabolites=False,
    )
    assert any(
        m["type"] == "metabolite_bioactivation_induction_synergy" and m["enzyme"] == "CYP2E1"
        for m in r_ie["mixture_interactions"]
    )
    assert not any(
        m["type"] == "metabolite_bioactivation_induction_synergy"
        for m in r_ie_no_met["mixture_interactions"]
    )
    assert {k: v["score"] for k, v in r_ie["organs"].items()} == {
        k: v["score"] for k, v in r_ei["organs"].items()
    }
    assert isinstance(json.dumps(r_ie), str)

    # 2. Parathion (-> Paraoxon on AChE) + Donepezil (AChE inhibitor)
    par = "CCOP(=S)(OCC)Oc1ccc([N+](=O)[O-])cc1"
    don = "COc1cc2CC(CC3CCN(Cc4ccccc4)CC3)C(=O)c2cc1OC"
    r_pd = engine.evaluate([("Parathion", par), ("Donepezil", don)])
    r_dp = engine.evaluate([("Donepezil", don), ("Parathion", par)])
    assert any(
        m["type"] == "metabolite_shared_pathway_accumulation" and m["enzyme"] == "AChE"
        for m in r_pd["mixture_interactions"]
    )
    assert {k: v["score"] for k, v in r_pd["organs"].items()} == {
        k: v["score"] for k, v in r_dp["organs"].items()
    }

    # 3. Atazanavir (UGT1A1 inhibitor) + Acetaminophen (phenolic O-glucuronidation)
    ata = "COC(=O)N[C@H](C(=O)N[C@@H](Cc1ccccc1)[C@@H](O)CN(Cc1ccc(-c2ccccn2)cc1)NC(=O)[C@@H](NC(=O)OC)C(C)(C)C)C(C)(C)C"
    apap = "CC(=O)Nc1ccc(O)cc1"
    r_apap = engine.evaluate([("Acetaminophen", apap)])
    r_aa = engine.evaluate([("Atazanavir", ata), ("Acetaminophen", apap)])
    r_aa_rev = engine.evaluate([("Acetaminophen", apap), ("Atazanavir", ata)])
    assert any(
        m["type"] == "phase2_conjugation_impairment" and m["enzyme"] == "UGT1A1"
        for m in r_aa["mixture_interactions"]
    )
    assert r_aa["organs"]["organ-liver"]["score"] > r_apap["organs"]["organ-liver"]["score"]
    assert {k: v["score"] for k, v in r_aa["organs"].items()} == {
        k: v["score"] for k, v in r_aa_rev["organs"].items()
    }


def test_dose_dependent_phase2_saturation_and_cascade_deduplication():
    apap = standardize_smiles("CC(=O)Nc1ccc(O)cc1", name="Acetaminophen")

    p2_none = assess_phase2_conjugation(apap)
    assert p2_none.retention_factor == pytest.approx(0.65, abs=1e-4)

    p2_325 = assess_phase2_conjugation(apap, dose_mg=325.0)
    p2_1000 = assess_phase2_conjugation(apap, dose_mg=1000.0)
    p2_4000 = assess_phase2_conjugation(apap, dose_mg=4000.0)
    assert p2_325.retention_factor < p2_1000.retention_factor < p2_4000.retention_factor

    engine = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False))
    r_apap = engine.evaluate(
        [{"name": "Acetaminophen", "smiles": "CC(=O)Nc1ccc(O)cc1", "dose_mg": 325.0, "route": "oral"}]
    )
    # Metabolite output still records NAPQI generation, while single-compound organ rules deduplicate the same CYP2E1 cascade.
    assert any(m["rule_id"] == "para_aminophenol_to_quinoneimine" for m in r_apap["metabolites"])
    assert not any(
        c["rule"] == "phase1_metabolite_bioactivation" and c["enzyme"] == "CYP2E1, CYP3A4"
        for c in r_apap["organs"]["organ-liver"]["contributions"]
    )

    # Cross-compound induction synergy (Rule M1) still fires when phenacetin/ethanol bioactivation is induced.
    r_iso_etoh = engine.evaluate([("Isoniazid", "NNC(=O)c1ccncc1"), ("Ethanol", "CCO")])
    assert any(
        m["type"] == "metabolite_bioactivation_induction_synergy" and m["enzyme"] == "CYP2E1"
        for m in r_iso_etoh["mixture_interactions"]
    )
