"""Unit tests for SMILES validation, standardization, and ECFP4 Tanimoto scoring."""

import pytest

from core.chemistry import (
    DEFAULT_MORGAN_BITS,
    InvalidSmilesError,
    compute_3d_shape_descriptors,
    inspect_stereochemistry,
    match_reference_ligands,
    standardize_batch,
    standardize_smiles,
    tanimoto_similarity,
)


def test_standardize_valid_smiles_strips_salt_and_neutralizes():
    salt = "CC(=O)Oc1ccccc1C(=O)[O-].[Na+]"
    neutral = "CC(=O)Oc1ccccc1C(=O)O"

    std_salt = standardize_smiles(salt, name="Sodium Aspirinate")
    std_neutral = standardize_smiles(neutral, name="Aspirin")

    assert std_salt.name == "Sodium Aspirinate"
    assert std_salt.canonical_smiles == std_neutral.canonical_smiles
    assert "." not in std_salt.canonical_smiles
    assert std_salt.descriptors["mw"] == pytest.approx(180.159, abs=0.1)


@pytest.mark.parametrize("bad_smiles", ["", "   ", "not_a_smiles", "C(C)(C)(C)(C)C", "c1ccc"])
def test_invalid_smiles_raises_error(bad_smiles: str):
    with pytest.raises(InvalidSmilesError):
        standardize_smiles(bad_smiles)


def test_standardize_batch_separates_valid_and_invalid():
    valid, invalid = standardize_batch(
        [
            ("Caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
            ("Broken", "not_a_smiles"),
            ("Empty", ""),
            "CC(=O)Nc1ccc(O)cc1",
        ]
    )

    assert len(valid) == 2
    assert [c.name for c in valid] == ["Caffeine", "Compound 4"]
    assert len(invalid) == 2
    assert [e["name"] for e in invalid] == ["Broken", "Empty"]


def test_morgan_ecfp4_and_tanimoto_properties():
    aspirin = standardize_smiles("CC(=O)Oc1ccccc1C(=O)O", name="Aspirin")
    salicylic = standardize_smiles("O=C(O)c1ccccc1O", name="Salicylic acid")
    caffeine = standardize_smiles("Cn1cnc2c1c(=O)n(C)c(=O)n2C", name="Caffeine")

    assert aspirin.fingerprint.GetNumBits() == DEFAULT_MORGAN_BITS
    assert tanimoto_similarity(aspirin.fingerprint, aspirin.fingerprint) == pytest.approx(1.0)

    sim_ab = tanimoto_similarity(aspirin.fingerprint, salicylic.fingerprint)
    sim_ba = tanimoto_similarity(salicylic.fingerprint, aspirin.fingerprint)
    sim_ac = tanimoto_similarity(aspirin.fingerprint, caffeine.fingerprint)

    assert sim_ab == pytest.approx(sim_ba)
    assert 0.0 < sim_ac < sim_ab < 1.0


def test_match_reference_ligands_filters_and_sorts():
    aspirin = standardize_smiles("CC(=O)Oc1ccccc1C(=O)O", name="Aspirin")
    refs = [
        {
            "name": "Caffeine",
            "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
            "action": "substrate",
            "data_status": "mock_seed",
        },
        {
            "name": "Aspirin",
            "smiles": "CC(=O)Oc1ccccc1C(=O)O",
            "action": "inhibitor",
            "data_status": "mock_seed",
        },
    ]

    matches = match_reference_ligands(aspirin, refs, threshold=0.5)
    assert len(matches) == 1
    assert matches[0].ligand_name == "Aspirin"
    assert matches[0].similarity == pytest.approx(1.0)


def test_chiral_ecfp4_stereochemistry_audit_and_3d_shape_descriptors():
    r_thal = standardize_smiles("O=C1CC[C@@H](N2C(=O)c3ccccc3C2=O)C(=O)N1", name="(R)-Thalidomide")
    s_thal = standardize_smiles("O=C1CC[C@H](N2C(=O)c3ccccc3C2=O)C(=O)N1", name="(S)-Thalidomide")
    flat_thal = standardize_smiles("O=C1CCC(N2C(=O)c3ccccc3C2=O)C(=O)N1", name="Racemic Thalidomide")

    s_nap = standardize_smiles("COc1ccc2cc([C@H](C)C(=O)O)ccc2c1", name="(S)-Naproxen")
    r_nap = standardize_smiles("COc1ccc2cc([C@@H](C)C(=O)O)ccc2c1", name="(R)-Naproxen")

    assert tanimoto_similarity(r_thal.fingerprint, s_thal.fingerprint) < 1.0
    assert tanimoto_similarity(s_nap.fingerprint, r_nap.fingerprint) < 1.0

    flat_stereo = inspect_stereochemistry(flat_thal.mol)
    s_stereo = inspect_stereochemistry(s_thal.mol)
    assert flat_stereo["chiral_centers_total"] == 1
    assert flat_stereo["unassigned_centers"] == 1
    assert flat_stereo["has_unassigned_stereocenters"] is True
    assert s_stereo["chiral_centers_total"] == 1
    assert s_stereo["unassigned_centers"] == 0
    assert s_stereo["has_unassigned_stereocenters"] is False

    shape = compute_3d_shape_descriptors(s_thal.canonical_smiles)
    assert shape["status"] == "ok"
    assert 0.0 <= shape["npr1"] <= shape["npr2"] <= 1.0
    assert shape["pbf"] >= 0.0
    assert shape["shape_class"] in ("rod-like", "disc-like", "sphere-like")
