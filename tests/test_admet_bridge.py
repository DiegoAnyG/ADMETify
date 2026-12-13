"""Unit tests for the modular ADMET bridge and its RDKit heuristic fallback."""

from core.admet_bridge import CYP_TARGETS, AdmetBridge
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
