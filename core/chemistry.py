"""Cheminformatics primitives for SMILES validation, standardization, and similarity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import QED, Descriptors, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize

DEFAULT_MORGAN_RADIUS = 2
DEFAULT_MORGAN_BITS = 2048

_FRAGMENT_CHOOSER = rdMolStandardize.LargestFragmentChooser()
_UNCHARGER = rdMolStandardize.Uncharger()
_MORGAN_GENERATORS: dict[tuple[int, int], Any] = {}


class InvalidSmilesError(ValueError):
    """Raised when an input string cannot be parsed or standardized as a valid SMILES."""


@dataclass(frozen=True)
class StandardizedCompound:
    """Normalized chemical structure with cached ECFP4 fingerprint and descriptors."""

    name: str
    input_smiles: str
    canonical_smiles: str
    mol: Chem.Mol
    fingerprint: Any
    descriptors: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary without RDKit C++ objects."""
        return {
            "name": self.name,
            "input_smiles": self.input_smiles,
            "canonical_smiles": self.canonical_smiles,
            "descriptors": dict(self.descriptors),
        }


@dataclass(frozen=True)
class LigandMatch:
    """Similarity match between a query compound and a reference enzyme ligand."""

    ligand_name: str
    ligand_smiles: str
    action: str
    similarity: float
    data_status: str
    source_note: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "ligand_name": self.ligand_name,
            "ligand_smiles": self.ligand_smiles,
            "action": self.action,
            "similarity": round(self.similarity, 4),
            "data_status": self.data_status,
            "source_note": self.source_note,
        }


def _get_morgan_generator(
    radius: int = DEFAULT_MORGAN_RADIUS,
    fp_size: int = DEFAULT_MORGAN_BITS,
) -> Any:
    key = (radius, fp_size)
    if key not in _MORGAN_GENERATORS:
        _MORGAN_GENERATORS[key] = rdFingerprintGenerator.GetMorganGenerator(
            radius=radius,
            fpSize=fp_size,
        )
    return _MORGAN_GENERATORS[key]


def compute_morgan_fingerprint(
    mol: Chem.Mol,
    radius: int = DEFAULT_MORGAN_RADIUS,
    fp_size: int = DEFAULT_MORGAN_BITS,
) -> Any:
    """Compute a Morgan (ECFP-like) binary fingerprint for an RDKit molecule."""
    if mol is None:
        raise ValueError("Cannot compute Morgan fingerprint for None molecule.")
    return _get_morgan_generator(radius=radius, fp_size=fp_size).GetFingerprint(mol)


def compute_descriptors(mol: Chem.Mol) -> dict[str, float]:
    """Compute core physicochemical descriptors used by ADME and audit outputs."""
    if mol is None:
        raise ValueError("Cannot compute descriptors for None molecule.")
    return {
        "mw": round(float(Descriptors.MolWt(mol)), 3),
        "logp": round(float(Descriptors.MolLogP(mol)), 3),
        "tpsa": round(float(Descriptors.TPSA(mol)), 3),
        "hbd": int(Descriptors.NumHDonors(mol)),
        "hba": int(Descriptors.NumHAcceptors(mol)),
        "rotatable_bonds": int(Descriptors.NumRotatableBonds(mol)),
        "heavy_atoms": int(mol.GetNumHeavyAtoms()),
        "qed": round(float(QED.qed(mol)), 4),
    }


def standardize_smiles(
    smiles: str,
    name: str | None = None,
    radius: int = DEFAULT_MORGAN_RADIUS,
    fp_size: int = DEFAULT_MORGAN_BITS,
) -> StandardizedCompound:
    """Validate, salt-strip, neutralize, canonicalize, and fingerprint a SMILES string."""
    if not isinstance(smiles, str):
        raise InvalidSmilesError(f"SMILES must be a string, got {type(smiles).__name__}.")

    cleaned = smiles.strip()
    if not cleaned:
        raise InvalidSmilesError("Empty SMILES string.")

    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(cleaned)
        if mol is None or mol.GetNumAtoms() == 0:
            raise InvalidSmilesError(f"Invalid SMILES string: {cleaned!r}")

        try:
            largest = _FRAGMENT_CHOOSER.choose(mol)
            neutral = _UNCHARGER.uncharge(largest)
            Chem.SanitizeMol(neutral)
        except Exception as exc:
            raise InvalidSmilesError(f"Failed to standardize SMILES {cleaned!r}: {exc}") from exc

    canonical = Chem.MolToSmiles(neutral, isomericSmiles=True, canonical=True)
    if not canonical:
        raise InvalidSmilesError(f"Could not generate canonical SMILES for {cleaned!r}")

    fp = compute_morgan_fingerprint(neutral, radius=radius, fp_size=fp_size)
    descriptors = compute_descriptors(neutral)
    resolved_name = name.strip() if isinstance(name, str) and name.strip() else canonical

    return StandardizedCompound(
        name=resolved_name,
        input_smiles=cleaned,
        canonical_smiles=canonical,
        mol=neutral,
        fingerprint=fp,
        descriptors=descriptors,
    )


def _unpack_batch_item(index: int, item: Any) -> tuple[str, Any]:
    if isinstance(item, str):
        return f"Compound {index + 1}", item
    if isinstance(item, tuple) and len(item) == 2:
        raw_name, raw_smiles = item
        label = str(raw_name).strip() if raw_name is not None and str(raw_name).strip() else f"Compound {index + 1}"
        return label, raw_smiles
    if isinstance(item, dict):
        raw_smiles = item.get("smiles", "")
        raw_name = item.get("name")
        label = str(raw_name).strip() if raw_name is not None and str(raw_name).strip() else f"Compound {index + 1}"
        return label, raw_smiles
    return f"Compound {index + 1}", item


def standardize_batch(
    items: Iterable[str | tuple[str, str] | dict[str, Any]],
) -> tuple[list[StandardizedCompound], list[dict[str, str]]]:
    """Standardize a sequence of SMILES inputs, separating valid and invalid entries."""
    valid: list[StandardizedCompound] = []
    invalid: list[dict[str, str]] = []

    for idx, item in enumerate(items):
        label, raw_smiles = _unpack_batch_item(idx, item)
        try:
            valid.append(standardize_smiles(raw_smiles, name=label))
        except InvalidSmilesError as exc:
            invalid.append(
                {
                    "name": label,
                    "input_smiles": "" if raw_smiles is None else str(raw_smiles),
                    "error": str(exc),
                }
            )
    return valid, invalid


def tanimoto_similarity(fp_a: Any, fp_b: Any) -> float:
    """Compute exact Tanimoto similarity between two RDKit bit vectors."""
    if fp_a is None or fp_b is None:
        raise ValueError("Both fingerprints must be non-None.")
    return float(DataStructs.TanimotoSimilarity(fp_a, fp_b))


def match_reference_ligands(
    compound: StandardizedCompound,
    reference_ligands: Sequence[dict[str, Any]],
    threshold: float = 0.0,
) -> list[LigandMatch]:
    """Measure ECFP4 Tanimoto similarity between a compound and reference enzyme ligands."""
    matches: list[LigandMatch] = []
    for ref in reference_ligands:
        ref_smiles = ref.get("smiles", "")
        ref_std = standardize_smiles(ref_smiles, name=ref.get("name"))
        sim = tanimoto_similarity(compound.fingerprint, ref_std.fingerprint)
        if sim >= threshold:
            matches.append(
                LigandMatch(
                    ligand_name=str(ref.get("name", ref_std.canonical_smiles)),
                    ligand_smiles=ref_std.canonical_smiles,
                    action=str(ref.get("action", "unknown")),
                    similarity=sim,
                    data_status=str(ref.get("data_status", "mock_seed")),
                    source_note=str(ref.get("source_note", "")),
                )
            )

    matches.sort(key=lambda m: (-m.similarity, m.ligand_name, m.action))
    return matches
