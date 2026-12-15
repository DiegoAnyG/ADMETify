"""Literature-curated SMARTS structural alerts for reactive metabolite bioactivation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rdkit import Chem
from rdkit.Chem import FilterCatalog

from core.chemistry import StandardizedCompound


@dataclass(frozen=True)
class BioactivationRule:
    """Definition of a reactive-metabolite structural alert rule."""

    alert_id: str
    name: str
    smarts: str
    pattern: Chem.Mol
    reactive_metabolite: str
    primary_enzymes: tuple[str, ...]
    target_organs: dict[str, float]
    mechanism_note: str
    literature_reference: str
    data_status: str = "literature_smarts_rule"


@dataclass(frozen=True)
class BioactivationAlert:
    """Triggered reactive-metabolite bioactivation alert for a standardized compound."""

    alert_id: str
    name: str
    reactive_metabolite: str
    primary_enzymes: tuple[str, ...]
    target_organs: dict[str, float]
    mechanism_note: str
    literature_reference: str
    data_status: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "alert_id": self.alert_id,
            "name": self.name,
            "reactive_metabolite": self.reactive_metabolite,
            "primary_enzymes": list(self.primary_enzymes),
            "target_organs": dict(self.target_organs),
            "mechanism_note": self.mechanism_note,
            "literature_reference": self.literature_reference,
            "data_status": self.data_status,
        }


def _compile_rule(
    *,
    alert_id: str,
    name: str,
    smarts: str,
    reactive_metabolite: str,
    primary_enzymes: tuple[str, ...],
    target_organs: dict[str, float],
    mechanism_note: str,
    literature_reference: str,
) -> BioactivationRule:
    pattern = Chem.MolFromSmarts(smarts)
    if pattern is None:
        raise ValueError(f"Invalid SMARTS pattern for bioactivation rule {alert_id!r}: {smarts!r}")
    return BioactivationRule(
        alert_id=alert_id,
        name=name,
        smarts=smarts,
        pattern=pattern,
        reactive_metabolite=reactive_metabolite,
        primary_enzymes=primary_enzymes,
        target_organs=target_organs,
        mechanism_note=mechanism_note,
        literature_reference=literature_reference,
    )


BIOACTIVATION_RULES: tuple[BioactivationRule, ...] = (
    _compile_rule(
        alert_id="para_aminophenol",
        name="Para-aminophenol / Para-acetamidophenol motif",
        smarts="[#7;H2,H1;!$([N+])]-c1ccc([#8;H1])cc1",
        reactive_metabolite="Quinoneimine (e.g., NAPQI-like electrophile)",
        primary_enzymes=("CYP2E1", "CYP3A4"),
        target_organs={"organ-liver": 0.40},
        mechanism_note=(
            "Two-electron oxidation yields electrophilic quinoneimine intermediates that "
            "deplete glutathione and form hepatic protein adducts."
        ),
        literature_reference="Kalgutkar et al. (2005) Curr. Drug Metab.; Dahlin et al. (1984) PNAS",
    ),
    _compile_rule(
        alert_id="para_alkoxyacetanilide",
        name="Para-alkoxyacetanilide bioactivation precursor",
        smarts="CC(=O)Nc1ccc(O[#6])cc1",
        reactive_metabolite="O-dealkylation to para-aminophenol / quinoneimine",
        primary_enzymes=("CYP2E1", "CYP1A2"),
        target_organs={"organ-liver": 0.35, "organ-kidney": 0.25},
        mechanism_note=(
            "Oxidative O-dealkylation generates acetaminophen/para-aminophenol species "
            "susceptible to reactive quinoneimine and nephrotoxic p-aminophenol formation."
        ),
        literature_reference="Kalgutkar et al. (2005) Curr. Drug Metab.; Stepan et al. (2011) Chem. Res. Toxicol.",
    ),
    _compile_rule(
        alert_id="catechol_hydroquinone",
        name="Catechol / Hydroquinone redox motif",
        smarts="c1cc([OH])c([OH])cc1",
        reactive_metabolite="Ortho-quinone / semiquinone electrophile",
        primary_enzymes=("CYP3A4", "CYP2E1"),
        target_organs={"organ-liver": 0.30},
        mechanism_note=(
            "Oxidation produces Michael-acceptor ortho-quinones and reactive oxygen species "
            "via redox cycling."
        ),
        literature_reference="Bolton et al. (2000) Chem. Res. Toxicol.; Kalgutkar et al. (2005)",
    ),
    _compile_rule(
        alert_id="primary_aniline",
        name="Primary aromatic amine (aniline)",
        smarts="[NX3;H2]c1ccccc1",
        reactive_metabolite="N-hydroxylamine / nitrosoarene reactive intermediate",
        primary_enzymes=("CYP1A2", "CYP2E1"),
        target_organs={"organ-liver": 0.35, "organ-kidney": 0.20},
        mechanism_note=(
            "N-hydroxylation followed by conjugation can yield nitrenium ions and covalent "
            "protein/DNA adducts."
        ),
        literature_reference="Stepan et al. (2011) Chem. Res. Toxicol.; Kalgutkar et al. (2005)",
    ),
    _compile_rule(
        alert_id="furan_ring",
        name="Furan heterocycle",
        smarts="c1ccoc1",
        reactive_metabolite="Furan epoxide / cis-enedial reactive intermediate",
        primary_enzymes=("CYP3A4", "CYP2E1"),
        target_organs={"organ-liver": 0.35, "organ-lungs": 0.25},
        mechanism_note=(
            "CYP-mediated ring epoxidation opens to a reactive cis-2-ene-1,4-dialdehyde "
            "that cross-links cellular nucleophiles."
        ),
        literature_reference="Peterson (2013) Chem. Res. Toxicol.; Kalgutkar et al. (2005)",
    ),
    _compile_rule(
        alert_id="thiophene_ring",
        name="Thiophene heterocycle",
        smarts="c1ccsc1",
        reactive_metabolite="Thiophene-S-oxide / thiophene epoxide",
        primary_enzymes=("CYP2C9", "CYP3A4"),
        target_organs={"organ-liver": 0.30},
        mechanism_note=(
            "Oxidative bioactivation forms electrophilic S-oxide or epoxide intermediates "
            "capable of mechanism-based CYP inactivation and covalent binding."
        ),
        literature_reference="Dansette et al. (2005) Chem. Res. Toxicol.; Stepan et al. (2011)",
    ),
    _compile_rule(
        alert_id="nitroaromatic",
        name="Nitroaromatic group",
        smarts="[$([NX3](=O)=O),$([NX3+](=O)[O-])]c1ccccc1",
        reactive_metabolite="Nitroso / N-hydroxylamine redox intermediates",
        primary_enzymes=("CYP2E1", "CYP3A4"),
        target_organs={"organ-liver": 0.30},
        mechanism_note=(
            "Nitroreduction generates reactive nitroso and hydroxylamine metabolites "
            "linked to idiosyncratic hepatotoxicity and oxidative stress."
        ),
        literature_reference="Boelsterli et al. (2006) Drug Metab. Rev.; Stepan et al. (2011)",
    ),
    _compile_rule(
        alert_id="hydrazine_hydrazide",
        name="Hydrazine / Hydrazide motif",
        smarts="[NX3;H2,H1][NX3;H2,H1]",
        reactive_metabolite="Acyl / alkyl radical and diazonium intermediates",
        primary_enzymes=("CYP2E1",),
        target_organs={"organ-liver": 0.40},
        mechanism_note=(
            "Metabolic activation yields reactive radical/acylating intermediates and "
            "elevated hepatocellular injury risk (e.g., isoniazid-like motif)."
        ),
        literature_reference="Metushi et al. (2011) Hepatology; Kalgutkar et al. (2005)",
    ),
    _compile_rule(
        alert_id="michael_acceptor_enone",
        name="Alpha,beta-unsaturated carbonyl (Michael acceptor)",
        smarts="[#6;!$([#6]([OX2H1])=[#6]([OX2H1]))]=[#6;!$([#6]([OX2H1])=[#6]([OX2H1]))]-[CX3]=O",
        reactive_metabolite="Direct soft electrophile (GSH / cysteine thiol adduct)",
        primary_enzymes=(),
        target_organs={"organ-liver": 0.35, "organ-gi": 0.25},
        mechanism_note=(
            "Conjugated enone undergoes 1,4-addition with cellular thiols, depleting "
            "glutathione and modifying cysteine residues directly (excluding enediol reductones such as ascorbate)."
        ),
        literature_reference="Aptula & Roberts (2006) Chem. Res. Toxicol.; Kalgutkar et al. (2005)",
    ),
    _compile_rule(
        alert_id="dihydrofuran_vinyl_ether",
        name="Fused dihydrofuran vinyl ether (aflatoxin-class epoxide precursor)",
        smarts="[#6;r5;H1]=[#6;r5;H1]-[OX2;r5]-[#6;r5]-[OX2]",
        reactive_metabolite="Exo-8,9-epoxide DNA-alkylating electrophile",
        primary_enzymes=("CYP3A4", "CYP1A2"),
        target_organs={"organ-liver": 0.45},
        mechanism_note=(
            "CYP3A4/CYP1A2 epoxidation of fused 2,3-dihydrofuran vinyl ethers (e.g., aflatoxin B1, "
            "sterigmatocystin) yields potent mutagenic/carcinogenic exo-epoxides that form guanine DNA adducts."
        ),
        literature_reference="Guengerich et al. (1998) Chem. Res. Toxicol.; Kalgutkar et al. (2005)",
    ),
    _compile_rule(
        alert_id="reactive_aldehyde",
        name="Reactive aldehyde motif",
        smarts="[CX3H1](=O)[#6,#1]",
        reactive_metabolite="Direct electrophilic Schiff-base / protein adduct former",
        primary_enzymes=(),
        target_organs={"organ-liver": 0.35, "organ-brain": 0.25},
        mechanism_note=(
            "Aldehyde carbonyl reacts directly with lysine amines and DNA bases when "
            "aldehyde dehydrogenase detoxification is exceeded."
        ),
        literature_reference="O'Brien et al. (2005) Chem.-Biol. Interact.; Stepan et al. (2011)",
    ),
    _compile_rule(
        alert_id="epoxide_aziridine",
        name="Strained epoxide / aziridine ring",
        smarts="[OX2,NX3]1[#6][#6]1",
        reactive_metabolite="Direct alkylating electrophile",
        primary_enzymes=(),
        target_organs={"organ-liver": 0.40, "organ-lungs": 0.30},
        mechanism_note=(
            "Three-membered strained heterocycle reacts directly with nucleophilic protein "
            "and nucleic acid sites."
        ),
        literature_reference="Kalgutkar et al. (2005) Curr. Drug Metab.",
    ),
    _compile_rule(
        alert_id="furoxan_benzofuroxan",
        name="Furoxan / Benzofuroxan 1,2,5-oxadiazole 2-oxide",
        smarts="[$([n+]([O-])on),$([N+]([O-])=C-C=N-O)]",
        reactive_metabolite="Thiol-reactive electrophilic N-oxide & nitric oxide (NO) donor / redox stress",
        primary_enzymes=(),
        target_organs={"organ-liver": 0.40, "organ-gi": 0.30, "organ-kidney": 0.25},
        mechanism_note=(
            "Furoxans and benzofuroxans react directly with cysteine thiols, trigger nitrosative/"
            "oxidative stress (ARE activation), and frequently exhibit micromolar cytotoxicity and Ames positivity."
        ),
        literature_reference="Cerecetto & Porcal (2005) Mini-Rev. Med. Chem.; Feelisch et al. (1992) J. Cardiovasc. Pharmacol.",
    ),
    _compile_rule(
        alert_id="heteroarene_n_oxide",
        name="Heteroarene N-oxide redox/bioreductive motif",
        smarts="[n+;X3;!$([n+]([O-])on)]([O-])",
        reactive_metabolite="Bioreductive N-oxide radical / hydroxylamine intermediate",
        primary_enzymes=("CYP3A4", "CYP2E1"),
        target_organs={"organ-liver": 0.30, "organ-kidney": 0.20},
        mechanism_note=(
            "Aromatic N-oxides undergo enzymatic one-electron bioreduction, generating DNA/protein-"
            "damaging radicals and triggering Brenk structural alerts."
        ),
        literature_reference="Cerecetto & Gonzalez (2008) Mini-Rev. Med. Chem.; Ganley et al. (2001) Bioorg. Med. Chem.",
    ),
    _compile_rule(
        alert_id="nitrofuran_nitroheteroarene",
        name="5-Nitroheteroarene (nitrofuran / nitrothiophene / nitroimidazole)",
        smarts="[$([NX3](=O)=O),$([NX3+](=O)[O-])][c;r5]",
        reactive_metabolite="Nitro anion radical & nitroso/hydroxylamine DNA-reactive species",
        primary_enzymes=("CYP2E1", "CYP1A2"),
        target_organs={"organ-liver": 0.40, "organ-lungs": 0.30},
        mechanism_note=(
            "5-membered nitroheteroarenes undergo rapid nitroreductase/CYP activation into mutagenic "
            "hydroxylamine intermediates and redox-cycling ROS (Kazius mutagen motif)."
        ),
        literature_reference="Boelsterli et al. (2006) Drug Metab. Rev.; Kazius et al. (2005) J. Med. Chem.",
    ),
    _compile_rule(
        alert_id="alkyl_halide_alkylator",
        name="Primary/unhindered alkyl halide electrophile",
        smarts="[CX4;H2,H3][Cl,Br,I]",
        reactive_metabolite="Direct SN2 DNA/protein alkylating agent",
        primary_enzymes=(),
        target_organs={"organ-liver": 0.35, "organ-lungs": 0.25},
        mechanism_note=(
            "Unhindered sp3 carbon-halide bond reacts directly with nucleophilic DNA and glutathione thiols."
        ),
        literature_reference="Kazius et al. (2005) J. Med. Chem.; Benigni & Bossa (2011) Chem. Rev.",
    ),
    _compile_rule(
        alert_id="nitroso_group",
        name="C-Nitroso electrophilic/mutagenic motif",
        smarts="[#6][NX2]=O",
        reactive_metabolite="Direct nitrosating / thiol-reactive electrophile",
        primary_enzymes=(),
        target_organs={"organ-liver": 0.40, "organ-kidney": 0.25},
        mechanism_note=(
            "Nitroso groups rapidly arylate or oxidize sulfhydryl residues and nucleic acid nucleophiles."
        ),
        literature_reference="Kazius et al. (2005) J. Med. Chem.; Kalgutkar et al. (2005)",
    ),
)


@dataclass(frozen=True)
class MedicinalChemistryAlert:
    """Medicinal-chemistry structural filter match (Brenk, PAINS, or NIH)."""

    catalog: str
    description: str
    data_status: str = "rdkit_filter_catalog"

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-serializable representation."""
        return {
            "catalog": self.catalog,
            "description": self.description,
            "data_status": self.data_status,
        }


_MEDCHEM_CATALOGS: dict[str, FilterCatalog.FilterCatalog] = {}


def _get_medchem_catalogs() -> dict[str, FilterCatalog.FilterCatalog]:
    if not _MEDCHEM_CATALOGS:
        specs = (
            ("brenk", FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK),
            ("pains", FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS),
            ("nih", FilterCatalog.FilterCatalogParams.FilterCatalogs.NIH),
        )
        for name, enum_val in specs:
            params = FilterCatalog.FilterCatalogParams()
            params.AddCatalog(enum_val)
            _MEDCHEM_CATALOGS[name] = FilterCatalog.FilterCatalog(params)
    return _MEDCHEM_CATALOGS


def detect_medicinal_chemistry_alerts(
    compound: StandardizedCompound,
) -> list[MedicinalChemistryAlert]:
    """Detect Brenk, PAINS, and NIH medicinal-chemistry alerts using RDKit FilterCatalog."""
    if not compound.applicability_domain.get("in_domain", True):
        return []

    seen: set[tuple[str, str]] = set()
    alerts: list[MedicinalChemistryAlert] = []
    for catalog_name, catalog in _get_medchem_catalogs().items():
        for entry in catalog.GetMatches(compound.mol):
            desc = str(entry.GetDescription())
            key = (catalog_name, desc)
            if key in seen:
                continue
            seen.add(key)
            alerts.append(MedicinalChemistryAlert(catalog=catalog_name, description=desc))
    alerts.sort(key=lambda item: (item.catalog, item.description))
    return alerts


def detect_bioactivation_alerts(compound: StandardizedCompound) -> list[BioactivationAlert]:
    """Detect reactive-metabolite structural alerts for an in-domain compound."""
    if not compound.applicability_domain.get("in_domain", True):
        return []

    alerts: list[BioactivationAlert] = []
    for rule in BIOACTIVATION_RULES:
        if compound.mol.HasSubstructMatch(rule.pattern):
            alerts.append(
                BioactivationAlert(
                    alert_id=rule.alert_id,
                    name=rule.name,
                    reactive_metabolite=rule.reactive_metabolite,
                    primary_enzymes=rule.primary_enzymes,
                    target_organs=dict(rule.target_organs),
                    mechanism_note=rule.mechanism_note,
                    literature_reference=rule.literature_reference,
                    data_status=rule.data_status,
                )
            )
    alerts.sort(key=lambda item: item.alert_id)
    return alerts
