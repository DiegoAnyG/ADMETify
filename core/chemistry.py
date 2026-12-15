"""Cheminformatics primitives for SMILES validation, standardization, and similarity."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Iterable, Sequence

from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import AllChem, QED, Descriptors, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

DEFAULT_MORGAN_RADIUS = 2
DEFAULT_MORGAN_BITS = 2048
ALLOWED_ORGANIC_ATOMIC_NUMS: frozenset[int] = frozenset(
    {1, 5, 6, 7, 8, 9, 15, 16, 17, 35, 53}
)
MIN_HEAVY_ATOMS = 3
MAX_MOLECULAR_WEIGHT = 1200.0

_FRAGMENT_CHOOSER = rdMolStandardize.LargestFragmentChooser()
_UNCHARGER = rdMolStandardize.Uncharger()
_PERM_CHARGE_N_SMARTS = Chem.MolFromSmarts("[#7+;H0;!$([#7+]-[O-])]")
_ACIDIC_GROUP_SMARTS = Chem.MolFromSmarts(
    "[$([CX3](=O)[OX2H1]),$([SX4](=O)(=O)[OX2H1]),$([PX4](=O)([OX2H1])[OX2H1])]"
)
_MORGAN_GENERATORS: dict[tuple[int, int, bool], Any] = {}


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
    applicability_domain: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary without RDKit C++ objects."""
        return {
            "name": self.name,
            "input_smiles": self.input_smiles,
            "canonical_smiles": self.canonical_smiles,
            "descriptors": dict(self.descriptors),
            "applicability_domain": dict(self.applicability_domain),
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
    include_chirality: bool = True,
) -> Any:
    key = (radius, fp_size, include_chirality)
    if key not in _MORGAN_GENERATORS:
        _MORGAN_GENERATORS[key] = rdFingerprintGenerator.GetMorganGenerator(
            radius=radius,
            fpSize=fp_size,
            includeChirality=include_chirality,
        )
    return _MORGAN_GENERATORS[key]


def compute_morgan_fingerprint(
    mol: Chem.Mol,
    radius: int = DEFAULT_MORGAN_RADIUS,
    fp_size: int = DEFAULT_MORGAN_BITS,
    include_chirality: bool = True,
) -> Any:
    """Compute a chirality-aware Morgan (ECFP-like) binary fingerprint for an RDKit molecule."""
    if mol is None:
        raise ValueError("Cannot compute Morgan fingerprint for None molecule.")
    return _get_morgan_generator(
        radius=radius,
        fp_size=fp_size,
        include_chirality=include_chirality,
    ).GetFingerprint(mol)


def inspect_stereochemistry(mol: Chem.Mol) -> dict[str, Any]:
    """Audit assigned and unassigned tetrahedral chiral centers for an RDKit molecule."""
    if mol is None:
        raise ValueError("Cannot inspect stereochemistry for None molecule.")
    centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)
    assigned = sum(1 for _, cfg in centers if cfg in ("R", "S"))
    unassigned = sum(1 for _, cfg in centers if cfg == "?")
    configurations = [f"{idx}:{cfg}" for idx, cfg in centers]
    return {
        "chiral_centers_total": len(centers),
        "assigned_centers": assigned,
        "unassigned_centers": unassigned,
        "configurations": configurations,
        "has_unassigned_stereocenters": unassigned > 0,
    }


def compute_descriptors(mol: Chem.Mol) -> dict[str, float]:
    """Compute core physicochemical, 3D-character, and stereochemical descriptors."""
    if mol is None:
        raise ValueError("Cannot compute descriptors for None molecule.")
    stereo = inspect_stereochemistry(mol)
    return {
        "mw": round(float(Descriptors.MolWt(mol)), 3),
        "logp": round(float(Descriptors.MolLogP(mol)), 3),
        "tpsa": round(float(Descriptors.TPSA(mol)), 3),
        "hbd": int(Descriptors.NumHDonors(mol)),
        "hba": int(Descriptors.NumHAcceptors(mol)),
        "rotatable_bonds": int(Descriptors.NumRotatableBonds(mol)),
        "heavy_atoms": int(mol.GetNumHeavyAtoms()),
        "formal_charge": int(Chem.GetFormalCharge(mol)),
        "permanent_charge_atoms": int(len(mol.GetSubstructMatches(_PERM_CHARGE_N_SMARTS))),
        "acidic_groups": int(len(mol.GetSubstructMatches(_ACIDIC_GROUP_SMARTS))),
        "qed": round(float(QED.qed(mol)), 4),
        "fraction_csp3": round(float(rdMolDescriptors.CalcFractionCSP3(mol)), 4),
        "chiral_centers": int(stereo["chiral_centers_total"]),
        "unassigned_chiral_centers": int(stereo["unassigned_centers"]),
        "spiro_atoms": int(rdMolDescriptors.CalcNumSpiroAtoms(mol)),
        "bridgehead_atoms": int(rdMolDescriptors.CalcNumBridgeheadAtoms(mol)),
    }


@lru_cache(maxsize=256)
def compute_3d_shape_descriptors(canonical_smiles: str) -> dict[str, Any]:
    """Generate an on-demand ETKDGv3+MMFF94 3D conformer and compute Sauer-Schwarz shape descriptors."""
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(canonical_smiles)
        if mol is None or mol.GetNumAtoms() == 0:
            return {"status": "embed_failed", "conformer_method": "ETKDGv3"}

        mol_h = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        params.useSmallRingTorsions = True
        cid = AllChem.EmbedMolecule(mol_h, params)
        if cid < 0:
            return {"status": "embed_failed", "conformer_method": "ETKDGv3"}

        conformer_method = "ETKDGv3"
        try:
            if AllChem.MMFFHasAllMoleculeParams(mol_h):
                AllChem.MMFFOptimizeMolecule(mol_h, maxIters=100)
                conformer_method = "ETKDGv3+MMFF94"
        except Exception:
            pass

        npr1 = round(float(rdMolDescriptors.CalcNPR1(mol_h)), 4)
        npr2 = round(float(rdMolDescriptors.CalcNPR2(mol_h)), 4)
        pbf = round(float(rdMolDescriptors.CalcPBF(mol_h)), 4)
        asphericity = round(float(rdMolDescriptors.CalcAsphericity(mol_h)), 4)
        spherocity = round(float(rdMolDescriptors.CalcSpherocityIndex(mol_h)), 4)
        rg = round(float(rdMolDescriptors.CalcRadiusOfGyration(mol_h)), 4)

    if npr1 < 0.50 and npr2 >= 0.75:
        shape_class = "rod-like"
    elif npr2 < 0.75:
        shape_class = "disc-like"
    else:
        shape_class = "sphere-like"

    return {
        "status": "ok",
        "conformer_method": conformer_method,
        "npr1": npr1,
        "npr2": npr2,
        "pbf": pbf,
        "asphericity": asphericity,
        "spherocity_index": spherocity,
        "radius_of_gyration": rg,
        "shape_class": shape_class,
    }


def check_applicability_domain(
    mol: Chem.Mol,
    descriptors: dict[str, float],
) -> dict[str, Any]:
    """Verify whether a standardized structure lies inside the organic small-molecule domain."""
    reasons: list[str] = []
    unsupported = sorted(
        {
            atom.GetSymbol()
            for atom in mol.GetAtoms()
            if atom.GetAtomicNum() not in ALLOWED_ORGANIC_ATOMIC_NUMS
        }
    )
    if unsupported:
        reasons.append(
            "Unsupported non-organic / heavy-metal elements for small-molecule domain: "
            + ", ".join(unsupported)
        )

    has_carbon = any(atom.GetAtomicNum() == 6 for atom in mol.GetAtoms())
    if not has_carbon:
        reasons.append("No carbon atoms present (inorganic compound outside organic small-molecule domain).")

    if int(descriptors.get("heavy_atoms", 0)) < MIN_HEAVY_ATOMS:
        reasons.append(f"Molecule too small (< {MIN_HEAVY_ATOMS} heavy atoms) for 2D ECFP4 screening.")

    if float(descriptors.get("mw", 0.0)) > MAX_MOLECULAR_WEIGHT:
        reasons.append(f"Molecular weight exceeds small-molecule limit (> {MAX_MOLECULAR_WEIGHT:.0f} Da).")

    in_domain = len(reasons) == 0
    return {
        "in_domain": in_domain,
        "status": "in_domain" if in_domain else "out_of_domain",
        "reasons": reasons,
        "unsupported_elements": unsupported,
    }


@lru_cache(maxsize=2048)
def _standardize_cached(
    cleaned: str,
    radius: int,
    fp_size: int,
) -> tuple[str, Chem.Mol, Any, dict[str, float], dict[str, Any]]:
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

    fp = compute_morgan_fingerprint(neutral, radius=radius, fp_size=fp_size, include_chirality=True)
    descriptors = compute_descriptors(neutral)
    ad_status = check_applicability_domain(neutral, descriptors)
    return canonical, neutral, fp, descriptors, ad_status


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

    canonical, neutral, fp, descriptors, ad_status = _standardize_cached(cleaned, radius, fp_size)
    resolved_name = name.strip() if isinstance(name, str) and name.strip() else canonical

    return StandardizedCompound(
        name=resolved_name,
        input_smiles=cleaned,
        canonical_smiles=canonical,
        mol=neutral,
        fingerprint=fp,
        descriptors=dict(descriptors),
        applicability_domain={
            **ad_status,
            "reasons": list(ad_status["reasons"]),
            "unsupported_elements": list(ad_status["unsupported_elements"]),
        },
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
