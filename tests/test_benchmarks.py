"""Tests for Applicability Domain guardrails, bioactivation, induction, and benchmarks."""

import json
from pathlib import Path

from benchmarks.calibrate_threshold import sweep_thresholds
from benchmarks.run_benchmarks import run_benchmark_suite
from core.admet_bridge import AdmetBridge
from core.bioactivation import detect_bioactivation_alerts
from core.chemistry import standardize_smiles
from core.mixture_engine import MixtureEngine


def test_out_of_domain_organometallics_are_rejected():
    engine = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False))
    res = engine.evaluate(
        [
            ("Dimethylmercury", "C[Hg]C"),
            ("Methylmercury chloride", "C[Hg]Cl"),
            ("Cisplatin", "[NH3][Pt]([NH3])(Cl)Cl"),
        ]
    )

    assert res["compound_count"] == 3
    assert res["in_domain_count"] == 0
    assert res["summary"]["out_of_domain_count"] == 3
    assert res["summary"]["max_organ_score"] == 0.0
    assert len(res["applicability_domain_warnings"]) == 3


def test_bioactivation_smarts_alerts_fire_on_known_toxophores():
    cases = [
        ("Acetaminophen", "CC(=O)Nc1ccc(O)cc1", "para_aminophenol"),
        ("Phenacetin", "CCOc1ccc(NC(C)=O)cc1", "para_alkoxyacetanilide"),
        ("Acetaldehyde", "CC=O", "reactive_aldehyde"),
        ("Isoniazid", "NNC(=O)c1ccncc1", "hydrazine_hydrazide"),
        ("Furosemide", "NS(=O)(=O)c1cc(C(=O)O)c(NCc2ccco2)cc1Cl", "furan_ring"),
    ]
    for name, smiles, expected_alert in cases:
        std = standardize_smiles(smiles, name=name)
        alert_ids = {a.alert_id for a in detect_bioactivation_alerts(std)}
        assert expected_alert in alert_ids, f"Expected {expected_alert!r} for {name}"

    for neg_name, neg_smiles in [
        ("D-Glucose", "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O"),
        ("Glycine", "NCC(=O)O"),
    ]:
        std = standardize_smiles(neg_smiles, name=neg_name)
        assert detect_bioactivation_alerts(std) == []


def test_isoniazid_plus_phenacetin_triggers_bioactivation_induction_synergy():
    engine = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False))
    iso = ("Isoniazid", "NNC(=O)c1ccncc1")
    phen = ("Phenacetin", "CCOc1ccc(NC(C)=O)cc1")

    only_iso = engine.evaluate([iso])
    only_phen = engine.evaluate([phen])
    mixture = engine.evaluate([iso, phen])

    synergies = [
        item
        for item in mixture["mixture_interactions"]
        if item["type"] == "bioactivation_induction_synergy" and item["enzyme"] == "CYP2E1"
    ]
    assert len(synergies) == 1
    assert "para_alkoxyacetanilide" in synergies[0]["bioactivation_alert_ids"]

    liver_mix = mixture["organs"]["organ-liver"]["score"]
    assert liver_mix > only_iso["organs"]["organ-liver"]["score"]
    assert liver_mix > only_phen["organs"]["organ-liver"]["score"]


def test_permanent_charge_blocks_bbb_for_peripheral_ache_inhibitors():
    bridge = AdmetBridge(prefer_ml=False)
    methyl_paraoxon = standardize_smiles("COP(=O)(OC)Oc1ccc([N+](=O)[O-])cc1", name="Methyl paraoxon")
    neostigmine = standardize_smiles("CN(C)C(=O)Oc1cccc([N+](C)(C)C)c1", name="Neostigmine")
    pyridostigmine = standardize_smiles("CN(C)C(=O)Oc1ccc[n+](C)c1", name="Pyridostigmine")

    pred_cns = bridge.predict(methyl_paraoxon)
    pred_neo = bridge.predict(neostigmine)
    pred_pyr = bridge.predict(pyridostigmine)

    assert pred_cns.access_factors["bbb_permeability"] > 0.70
    assert pred_neo.access_factors["bbb_permeability"] < 0.25
    assert pred_pyr.access_factors["bbb_permeability"] < 0.25


def test_out_of_sample_scientific_benchmark_and_ablation():
    report = run_benchmark_suite()

    assert report["zero_leakage"]["passed"] is True
    assert report["single_positives"]["sensitivity"] >= 0.85
    # With QSAR active + healthy-baseline HPA IHC, Top-2 organ accuracy is 66.7%
    # (Valdecoxib missed on COX-2 + inducible COX-2/MAO-A HPA IHC baseline).
    assert report["single_positives"]["top2_organ_accuracy"] >= 0.65
    assert report["mixture_positives"]["detection_rate"] == 1.0
    assert report["negative_controls"]["specificity"] == 1.0
    assert report["chembl_inactives"]["total"] >= 15
    assert report["chembl_inactives"]["specificity"] >= 0.80
    assert report["qsar_ablation"] is not None
    assert report["qsar_ablation"]["specificity_gain"] > 0.15
    assert report["out_of_domain"]["rejection_rate"] == 1.0
    assert report["bbb_ablation"]["ablation_improved_separation"] is True
    assert (
        report["bbb_ablation"]["full_brain_score_delta"]
        > report["bbb_ablation"]["ablated_brain_score_delta"]
    )
    assert report["phase1_metabolism"] is not None
    assert report["phase1_metabolism"]["total"] >= 5
    assert report["phase1_metabolism"]["detection_rate"] == 1.0
    assert report["phase1_metabolism"]["ablation_gain"] >= 0.60


def test_chembl_inactives_provenance_and_calibration_tradeoff():
    inact_path = Path(__file__).resolve().parent.parent / "benchmarks" / "chembl_inactives.json"
    payload = json.loads(inact_path.read_text(encoding="utf-8"))
    assert len(payload["inactives"]) >= 15
    for item in payload["inactives"]:
        assert item["molecule_chembl_id"].startswith("CHEMBL")
        assert float(item["normalized_value_nM"]) >= 50000.0

    rows = sweep_thresholds(thresholds=(0.25, 0.40, 0.55))
    assert rows[-1]["chembl_inactive_specificity"] > rows[0]["chembl_inactive_specificity"]
