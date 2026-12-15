"""Unit tests for subgraph schema integrity and deterministic mixture evaluation."""

import json

import pytest

from core.admet_bridge import AdmetBridge
from core.chemistry import InvalidSmilesError, standardize_smiles
from core.mixture_engine import MixtureEngine, combine_risks, load_subgraph

KETOCONAZOLE = "CC(=O)N1CCN(CC1)c2ccc(OCC3COC(Cn4ccnc4)(O3)c5ccc(Cl)cc5Cl)cc2"
MIDAZOLAM = "Cc1ncc2n1-c3ccc(Cl)cc3C(=NC2)c4ccccc4F"
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
INDOMETHACIN = "COc1ccc2c(c1)c(CC(=O)O)c(C)n2C(=O)c3ccc(Cl)cc3"
DONEPEZIL = "COc1cc2CC(CC3CCN(Cc4ccccc4)CC3)C(=O)c2cc1OC"


def test_enzymes_subgraph_schema_and_curated_provenance():
    subgraph = load_subgraph()
    assert subgraph["_metadata"]["data_status"] in (
        "mock_seed_unvalidated",
        "chembl_hpa_curated_with_probe_seeds",
        "chembl_hpa_gtex_curated_with_probe_seeds",
    )

    organs = subgraph["organs"]
    expected_organs = {
        "organ-brain",
        "organ-lungs",
        "organ-heart",
        "organ-liver",
        "organ-kidney",
        "organ-gi",
    }
    assert set(organs.keys()) == expected_organs

    enzymes = subgraph["enzymes"]
    assert 30 <= len(enzymes) <= 45
    symbols = {e["symbol"] for e in enzymes}
    for required in (
        "CYP3A4",
        "CYP2D6",
        "CYP2C9",
        "CYP1A2",
        "AChE",
        "COX-1",
        "COX-2",
        "MAO-A",
        "hERG",
        "BSEP",
        "P-gp",
        "BCRP",
        "Cav1.2",
        "Nav1.5",
        "5-HT2B",
        "D2",
        "H1",
        "M1",
        "M3",
        "MOR",
        "SERT",
        "DAT",
        "NET",
        "nAChR-a7",
    ):
        assert required in symbols

    for enz in enzymes:
        assert enz["data_status"] in (
            "chembl_hpa_gtex_curated",
            "chembl_gtex_bowes_curated",
            "chembl_hpa_curated",
            "chembl_curated_hpa_fallback",
            "mock_seed",
        )
        assert enz["target_chembl_id"].startswith("CHEMBL")
        assert enz["ensembl_id"].startswith("ENSG")
        assert "gtex_metadata" in enz
        assert enz["organs_data_status"] in (
            "hpa_ihc_gtex_rna_hybrid",
            "gtex_rna_curated_hpa_ihc_absent",
            "gtex_v8_rna_curated",
            "gtex_v8_rna_with_anatomical_nucleus_floor",
            "gtex_v8_low_tpm_with_anatomical_floor",
            "bowes_anatomical_literature_fallback",
            "hpa_ihc_curated",
            "hpa_ihc_absent_literature_fallback",
        )
        assert enz["role"] in ("biotransformation", "toxicity_target")
        for oid, weight in enz["organs"].items():
            assert oid in organs
            assert 0.0 <= weight <= 1.0
        for lig in enz["reference_ligands"]:
            assert lig["data_status"] in ("chembl_curated", "fda_probe_curated", "mock_seed")
            assert lig["action"] in ("inhibitor", "substrate", "inducer")
            if lig["data_status"] == "chembl_curated":
                assert lig["molecule_chembl_id"].startswith("CHEMBL")
                assert lig["pchembl_value"] >= 5.0
            standardize_smiles(lig["smiles"], name=lig["name"])


def test_combine_risks_is_bounded_and_order_independent():
    assert combine_risks([]) == 0.0
    a = combine_risks([0.2, 0.5, 0.3])
    b = combine_risks([0.3, 0.2, 0.5])
    assert a == b
    assert 0.0 < a < 1.0
    assert combine_risks([1.2, 0.4]) == 1.0


def test_cyp3a4_inhibitor_plus_substrate_triggers_mixture_conflict():
    engine = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False))

    only_keto = engine.evaluate([("Ketoconazole", KETOCONAZOLE)])
    only_mida = engine.evaluate([("Midazolam", MIDAZOLAM)])
    mixture = engine.evaluate([("Ketoconazole", KETOCONAZOLE), ("Midazolam", MIDAZOLAM)])

    assert mixture["is_mixture"] is True
    assert mixture["admet_backend"] == "rdkit_fallback"
    assert mixture["data_status"] in (
        "mock_seed_unvalidated",
        "chembl_hpa_curated_with_probe_seeds",
        "chembl_hpa_gtex_curated_with_probe_seeds",
    )

    conflicts = [
        item
        for item in mixture["mixture_interactions"]
        if item["type"] == "biotransformation_conflict" and item["enzyme"] == "CYP3A4"
    ]
    assert len(conflicts) == 1
    cyp_conflict = conflicts[0]
    assert cyp_conflict["inhibitor_compound"] == "Ketoconazole"
    assert cyp_conflict["substrate_compound"] == "Midazolam"
    assert "organ-liver" in cyp_conflict["affected_organs"]

    liver_mix = mixture["organs"]["organ-liver"]["score"]
    liver_keto = only_keto["organs"]["organ-liver"]["score"]
    liver_mida = only_mida["organs"]["organ-liver"]["score"]

    assert liver_mix > liver_keto
    assert liver_mix > liver_mida
    assert 0.0 <= liver_mix <= 1.0

    conflict_contribs = [
        c
        for c in mixture["organs"]["organ-liver"]["contributions"]
        if c["rule"] == "mixture_biotransformation_conflict" and c["enzyme"] == "CYP3A4"
    ]
    assert len(conflict_contribs) == 1
    assert conflict_contribs[0]["compounds"] == ["Ketoconazole", "Midazolam"]


def test_shared_pathway_accumulation_on_cox1():
    engine = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False))

    only_aspirin = engine.evaluate([("Aspirin", ASPIRIN)])
    only_indomethacin = engine.evaluate([("Indomethacin", INDOMETHACIN)])
    mixture = engine.evaluate([("Aspirin", ASPIRIN), ("Indomethacin", INDOMETHACIN)])

    shared = [
        item
        for item in mixture["mixture_interactions"]
        if item["type"] == "shared_pathway_accumulation" and item["enzyme"] == "COX-1"
    ]
    assert len(shared) == 1
    assert mixture["organs"]["organ-gi"]["score"] > only_aspirin["organs"]["organ-gi"]["score"]
    assert mixture["organs"]["organ-gi"]["score"] > only_indomethacin["organs"]["organ-gi"]["score"]
    assert 0.0 <= mixture["organs"]["organ-gi"]["score"] <= 1.0


def test_brain_contribution_scales_with_bbb_permeability():
    engine = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False))
    res = engine.evaluate([("Donepezil", DONEPEZIL)])

    expected_bbb = res["compounds"][0]["admet"]["access_factors"]["bbb_permeability"]
    ache_brain = [
        c
        for c in res["organs"]["organ-brain"]["contributions"]
        if c["enzyme"] == "AChE" and c["rule"] == "single_compound_enzyme_perturbation"
    ]
    assert len(ache_brain) == 1
    assert ache_brain[0]["adme_gate"] == "bbb_permeability"
    assert ache_brain[0]["adme_factor"] == pytest.approx(expected_bbb, abs=1e-4)


def test_mixture_evaluation_is_order_independent_and_json_serializable():
    engine = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False))
    res_ab = engine.evaluate([("Ketoconazole", KETOCONAZOLE), ("Midazolam", MIDAZOLAM)])
    res_ba = engine.evaluate([("Midazolam", MIDAZOLAM), ("Ketoconazole", KETOCONAZOLE)])

    scores_ab = {oid: data["score"] for oid, data in res_ab["organs"].items()}
    scores_ba = {oid: data["score"] for oid, data in res_ba["organs"].items()}
    assert scores_ab == scores_ba

    serialized = json.dumps(res_ab)
    assert isinstance(serialized, str) and len(serialized) > 0


def test_strict_mode_rejects_invalid_smiles():
    engine = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False))
    with pytest.raises(InvalidSmilesError):
        engine.evaluate(["invalid_smiles"], strict=True)

    lenient = engine.evaluate(["invalid_smiles", ("Aspirin", ASPIRIN)], strict=False)
    assert lenient["compound_count"] == 1
    assert len(lenient["invalid_inputs"]) == 1


def test_stereochemistry_audit_flags_unassigned_thalidomide():
    engine = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False))
    flat_res = engine.evaluate([("Thalidomide", "O=C1CCC(N2C(=O)c3ccccc3C2=O)C(=O)N1")])
    s_res = engine.evaluate([("(S)-Thalidomide", "O=C1CC[C@H](N2C(=O)c3ccccc3C2=O)C(=O)N1")])

    assert flat_res["summary"]["unassigned_stereocenter_count"] == 1
    assert len(flat_res["stereochemistry_warnings"]) == 1
    assert "unassigned chiral" in flat_res["stereochemistry_warnings"][0]

    assert s_res["summary"]["unassigned_stereocenter_count"] == 0
    assert s_res["stereochemistry_warnings"] == []
