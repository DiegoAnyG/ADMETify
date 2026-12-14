"""Curated demonstration presets and SMILES text parsing helpers."""

from __future__ import annotations

PRESET_EXAMPLES: dict[str, dict[str, str]] = {
    "CYP3A4 Mixture Conflict (Ketoconazole + Midazolam)": {
        "description": (
            "Demonstrates a metabolic drug-drug interaction conflict: Ketoconazole "
            "(CYP3A4 inhibitor) paired with Midazolam (CYP3A4 probe substrate)."
        ),
        "input_text": (
            "Ketoconazole, CC(=O)N1CCN(CC1)c2ccc(OCC3COC(Cn4ccnc4)(O3)c5ccc(Cl)cc5Cl)cc2\n"
            "Midazolam, Cc1ncc2n1-c3ccc(Cl)cc3C(=NC2)c4ccccc4F"
        ),
    },
    "NSAID Shared Pathway (Aspirin + Indomethacin)": {
        "description": (
            "Demonstrates convergent shared-pathway accumulation on COX-1 across GI, "
            "renal, and cardiovascular compartments."
        ),
        "input_text": (
            "Aspirin, CC(=O)Oc1ccccc1C(=O)O\n"
            "Indomethacin, COc1ccc2c(c1)c(CC(=O)O)c(C)n2C(=O)c3ccc(Cl)cc3"
        ),
    },
    "CNS AChE Target (Donepezil)": {
        "description": (
            "Single-compound brain-penetrant acetylcholinesterase inhibitor gated by "
            "BBB permeability."
        ),
        "input_text": "Donepezil, COc1cc2CC(CC3CCN(Cc4ccccc4)CC3)C(=O)c2cc1OC",
    },
    "Negative Control (D-Glucose)": {
        "description": (
            "Endogenous sugar control showing zero hits above similarity threshold and "
            "triggering the applicability-domain notice."
        ),
        "input_text": "D-Glucose, OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",
    },
    "Bioactivation + Induction (Isoniazid + Phenacetin)": {
        "description": (
            "Demonstrates CYP2E1 induction paired with a para-alkoxyacetanilide bioactivation "
            "substrate forming hepatotoxic/nephrotoxic reactive intermediates."
        ),
        "input_text": (
            "Isoniazid, NNC(=O)c1ccncc1\n"
            "Phenacetin, CCOc1ccc(NC(C)=O)cc1"
        ),
    },
    "Out-of-Domain Guardrail (Dimethylmercury)": {
        "description": (
            "Heavy-metal organometallic control rejected by the organic small-molecule "
            "applicability domain instead of being misleadingly scored as safe."
        ),
        "input_text": "Dimethylmercury, C[Hg]C",
    },
    "Phase I Bioactivation (Ethanol -> Acetaldehyde)": {
        "description": (
            "Simulates ADH1/CYP2E1 primary alcohol oxidation turning benign ethanol "
            "into reactive acetaldehyde (hepatic/CNS alert)."
        ),
        "input_text": "Ethanol, CCO",
    },
    "Pro-toxicant Desulfuration (Parathion -> Paraoxon)": {
        "description": (
            "Simulates CYP oxidative desulfuration (P=S -> P=O) converting latent "
            "parathion into an active AChE inhibitor (paraoxon)."
        ),
        "input_text": "Parathion, CCOP(=S)(OCC)Oc1ccc([N+](=O)[O-])cc1",
    },
    "Metabolite DDI Synergy (Isoniazid + Ethanol)": {
        "description": (
            "Demonstrates CYP2E1 induction by isoniazid amplifying Phase I oxidation of "
            "ethanol into reactive acetaldehyde."
        ),
        "input_text": (
            "Isoniazid, NNC(=O)c1ccncc1\n"
            "Ethanol, CCO"
        ),
    },
    "Cardiac hERG Safety Screen (Astemizole)": {
        "description": (
            "Demonstrates ICH S7B cardiac potassium channel (hERG / KCNH2) inhibition "
            "screening on a withdrawn QT-prolonging antihistamine."
        ),
        "input_text": "Astemizole, COc1ccc(CCN2CCC(Nc3nc4ccccc4n3Cc3ccc(F)cc3)CC2)cc1",
    },
    "Cholestatic DILI / BSEP Screen (Bosentan)": {
        "description": (
            "Demonstrates bile salt export pump (BSEP / ABCB11) inhibition screening "
            "for drug-induced cholestatic hepatotoxicity."
        ),
        "input_text": "Bosentan, COc1ccccc1Oc1c(NS(=O)(=O)c2ccc(C(C)(C)C)cc2)nc(-c2ncccn2)nc1OCCO",
    },
}

DEFAULT_PRESET_NAME = "CYP3A4 Mixture Conflict (Ketoconazole + Midazolam)"


def parse_smiles_text(raw_text: str) -> list[tuple[str, str] | str]:
    """Parse multi-line user input supporting 'Name, SMILES', 'Name\\tSMILES', or bare SMILES."""
    entries: list[tuple[str, str] | str] = []
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "\t" in stripped:
            name, smiles = stripped.split("\t", 1)
            if name.strip() and smiles.strip():
                entries.append((name.strip(), smiles.strip()))
                continue
        if "," in stripped:
            name, smiles = stripped.split(",", 1)
            if name.strip() and smiles.strip():
                entries.append((name.strip(), smiles.strip()))
                continue
        entries.append(stripped)
    return entries
