"""Rule-based human Phase I biotransformation simulator using RDKit reaction SMARTS."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any

from rdkit import Chem
from rdkit.Chem import AllChem

from core.bioactivation import BioactivationAlert, detect_bioactivation_alerts
from core.chemistry import StandardizedCompound, standardize_smiles

_OH_PATTERN = Chem.MolFromSmarts("[OX2H1]")


@dataclass(frozen=True)
class Phase1ReactionRule:
    """Definition of a single deterministic Phase I biotransformation rule."""

    rule_id: str
    name: str
    smarts: str
    reaction: Any
    primary_enzymes: tuple[str, ...]
    empirical_probability: float
    mechanism_note: str
    literature_reference: str
    data_status: str = "literature_phase1_smarts"


@dataclass(frozen=True)
class SimulatedMetabolite:
    """Generated, standardized Phase I metabolite candidate linked to its parent."""

    parent_name: str
    parent_smiles: str
    metabolite_name: str
    canonical_smiles: str
    rule_id: str
    rule_name: str
    primary_enzymes: tuple[str, ...]
    generation: int
    formation_probability: float
    pathway: tuple[str, ...]
    compound: StandardizedCompound
    data_status: str = "literature_phase1_smarts"

    def to_dict(
        self,
        *,
        bioactivation_alerts: list[BioactivationAlert] | None = None,
        new_bioactivation_alert_ids: list[str] | None = None,
        novel_enzyme_activations: list[str] | None = None,
    ) -> dict[str, Any]:
        """Return a JSON-serializable summary without RDKit C++ objects."""
        payload: dict[str, Any] = {
            "parent_name": self.parent_name,
            "parent_smiles": self.parent_smiles,
            "metabolite_name": self.metabolite_name,
            "canonical_smiles": self.canonical_smiles,
            "rule_id": self.rule_id,
            "rule_name": self.rule_name,
            "primary_enzymes": list(self.primary_enzymes),
            "generation": self.generation,
            "formation_probability": round(self.formation_probability, 4),
            "pathway": list(self.pathway),
            "descriptors": dict(self.compound.descriptors),
            "data_status": self.data_status,
        }
        if bioactivation_alerts is not None:
            payload["bioactivation_alerts"] = [a.to_dict() for a in bioactivation_alerts]
        if new_bioactivation_alert_ids is not None:
            payload["new_bioactivation_alert_ids"] = list(new_bioactivation_alert_ids)
        if novel_enzyme_activations is not None:
            payload["novel_enzyme_activations"] = list(novel_enzyme_activations)
        return payload


def _compile_reaction(
    *,
    rule_id: str,
    name: str,
    smarts: str,
    primary_enzymes: tuple[str, ...],
    empirical_probability: float,
    mechanism_note: str,
    literature_reference: str,
) -> Phase1ReactionRule:
    reaction = AllChem.ReactionFromSmarts(smarts)
    if reaction is None:
        raise ValueError(f"Invalid reaction SMARTS for Phase I rule {rule_id!r}: {smarts!r}")
    return Phase1ReactionRule(
        rule_id=rule_id,
        name=name,
        smarts=smarts,
        reaction=reaction,
        primary_enzymes=primary_enzymes,
        empirical_probability=float(empirical_probability),
        mechanism_note=mechanism_note,
        literature_reference=literature_reference,
    )


PHASE1_RULES: tuple[Phase1ReactionRule, ...] = (
    _compile_reaction(
        rule_id="ester_hydrolysis",
        name="Carboxylesterase ester hydrolysis",
        smarts="[CX3:1](=[OX1:2])[OX2:3][#6;!$(C=O):4]>>[CX3:1](=[OX1:2])[OX2H1].[OX2H1:3][#6:4]",
        primary_enzymes=("CES1", "CES2"),
        empirical_probability=0.60,
        mechanism_note=(
            "Hydrolytic cleavage of carboxylic esters yields the free carboxylic acid "
            "and alcohol, activating ester prodrugs (e.g., ACE inhibitors) or clearing soft esters."
        ),
        literature_reference="Ridder & Wagener (2008) ChemMedChem (SyGMa); Laizure et al. (2013)",
    ),
    _compile_reaction(
        rule_id="oxidative_desulfuration",
        name="Phosphorothioate oxidative desulfuration",
        smarts="[P:1]=[S]>>[P:1]=[O]",
        primary_enzymes=("CYP3A4", "CYP2C9"),
        empirical_probability=0.55,
        mechanism_note=(
            "CYP-catalyzed replacement of P=S by P=O converts latent phosphorothioate "
            "pro-toxicants into potent oxon acetylcholinesterase inhibitors."
        ),
        literature_reference="Kalgutkar et al. (2005); Buratti et al. (2003) Drug Metab. Dispos.",
    ),
    _compile_reaction(
        rule_id="primary_alcohol_oxidation",
        name="Primary alcohol oxidation to aldehyde",
        smarts="[CX4;H2:1][OX2H1:2]>>[CX3H1:1]=[OX1:2]",
        primary_enzymes=("ADH1", "CYP2E1"),
        empirical_probability=0.55,
        mechanism_note=(
            "Alcohol dehydrogenase and CYP2E1 oxidize primary alcohols into reactive aldehydes "
            "capable of adducting proteins when ALDH clearance is exceeded."
        ),
        literature_reference="Ridder & Wagener (2008) ChemMedChem; O'Brien et al. (2005)",
    ),
    _compile_reaction(
        rule_id="aromatic_o_dealkylation",
        name="Aromatic O-dealkylation",
        smarts="[c:1][OX2:2][CX4;H2,H3]>>[c:1][OX2H1:2]",
        primary_enzymes=("CYP2D6", "CYP1A2", "CYP2E1"),
        empirical_probability=0.50,
        mechanism_note=(
            "Oxidative cleavage of aryl alkyl ethers exposes phenolic hydroxyls "
            "(e.g., phenacetin to acetaminophen, codeine to morphine)."
        ),
        literature_reference="Ridder & Wagener (2008) ChemMedChem (SyGMa); Kalgutkar et al. (2005)",
    ),
    _compile_reaction(
        rule_id="n_dealkylation_tertiary",
        name="Tertiary amine N-dealkylation",
        smarts="[NX3;H0;!$([N]([#6])=O);!$([n]):1]([#6:2])([#6:3])[CX4;H2,H3;!$([CH2][O,N,S])]>>[NX3;H1:1]([#6:2])[#6:3]",
        primary_enzymes=("CYP3A4", "CYP2D6"),
        empirical_probability=0.40,
        mechanism_note=(
            "Alpha-hydroxylation adjacent to tertiary aliphatic/cyclic amines removes an N-alkyl "
            "group to form the secondary amine metabolite."
        ),
        literature_reference="Ridder & Wagener (2008) ChemMedChem (SyGMa)",
    ),
    _compile_reaction(
        rule_id="n_dealkylation_secondary",
        name="Secondary amine N-dealkylation",
        smarts="[NX3;H1;!$([N]=O);!$([n]):1]([#6;!$(C=O):2])[CX4;H2,H3;!$([CH2][O,N,S])]>>[NX3;H2:1][#6:2]",
        primary_enzymes=("CYP3A4", "CYP2D6"),
        empirical_probability=0.35,
        mechanism_note="Oxidative N-dealkylation converts secondary amines to primary amines.",
        literature_reference="Ridder & Wagener (2008) ChemMedChem (SyGMa)",
    ),
    _compile_reaction(
        rule_id="para_aminophenol_to_quinoneimine",
        name="Para-aminophenol oxidation to quinoneimine",
        smarts="[NX3;H1,H2:1]-[c:2]1[c:3][c:4][c:5]([OX2H1:6])[c:7][c:8]1>>[NX2:1]=[C:2]1[C:3]=[C:4][C:5](=[OX1:6])[C:7]=[C:8]1",
        primary_enzymes=("CYP2E1", "CYP3A4"),
        empirical_probability=0.35,
        mechanism_note=(
            "Two-electron CYP oxidation of para-aminophenol / para-acetamidophenol scaffolds "
            "generates electrophilic quinoneimines (e.g., NAPQI)."
        ),
        literature_reference="Dahlin et al. (1984) PNAS; Kalgutkar et al. (2005)",
    ),
    _compile_reaction(
        rule_id="sulfoxide_oxidation",
        name="Thioether S-oxidation to sulfoxide",
        smarts="[#6:1][SX2;H0:2][#6:3]>>[#6:1][SX3:2](=O)[#6:3]",
        primary_enzymes=("CYP3A4", "FMO3"),
        empirical_probability=0.35,
        mechanism_note="Flavin monooxygenase and CYP oxidation converts sulfides to sulfoxides.",
        literature_reference="Ridder & Wagener (2008) ChemMedChem (SyGMa)",
    ),
    _compile_reaction(
        rule_id="nitro_reduction_to_hydroxylamine",
        name="Aromatic nitro reduction to hydroxylamine",
        smarts="[c:1][$([NX3](=O)=O),$([NX3+](=O)[O-])]>>[c:1][NX3H1][OX2H1]",
        primary_enzymes=("CYP2E1", "NQO1"),
        empirical_probability=0.30,
        mechanism_note="Reductive bioactivation of aryl nitro groups generates arylhydroxylamines.",
        literature_reference="Boelsterli et al. (2006) Drug Metab. Rev.",
    ),
    _compile_reaction(
        rule_id="alkene_epoxidation",
        name="Unhindered alkene epoxidation",
        smarts="[CX3;H1,H2;!$(C=O);!$(C-C=O):1]=[CX3;H1,H2;!$(C=O);!$(C-C=O):2]>>[C:1]1[O][C:2]1",
        primary_enzymes=("CYP3A4", "CYP2E1"),
        empirical_probability=0.30,
        mechanism_note="CYP epoxidation converts accessible alkenes into strained oxirane electrophiles.",
        literature_reference="Ridder & Wagener (2008) ChemMedChem; Kalgutkar et al. (2005)",
    ),
    _compile_reaction(
        rule_id="amide_hydrolysis",
        name="Arylamide hydrolysis",
        smarts="[CX3:1](=[OX1:2])[NX3;H1:3][c:4]>>[CX3:1](=[OX1:2])[OX2H1].[NX3H2:3][c:4]",
        primary_enzymes=("CES1", "CES2"),
        empirical_probability=0.25,
        mechanism_note="Amidase/esterase hydrolysis cleaves anilides to potentially toxic primary anilines.",
        literature_reference="Ridder & Wagener (2008) ChemMedChem (SyGMa)",
    ),
    _compile_reaction(
        rule_id="sulfoxide_to_sulfone",
        name="Sulfoxide oxidation to sulfone",
        smarts="[#6:1][SX3:2](=[OX1:3])[#6:4]>>[#6:1][SX4:2](=[OX1:3])(=O)[#6:4]",
        primary_enzymes=("CYP3A4",),
        empirical_probability=0.25,
        mechanism_note="Sequential S-oxidation converts sulfoxides to sulfones.",
        literature_reference="Ridder & Wagener (2008) ChemMedChem (SyGMa)",
    ),
)


def _is_polyol_or_sugar(compound: StandardizedCompound) -> bool:
    """Avoid oxidizing endogenous polyols/carbohydrates (e.g., D-Glucose, D-Mannitol)."""
    oh_count = len(compound.mol.GetSubstructMatches(_OH_PATTERN))
    return (
        oh_count >= 3
        and float(compound.descriptors.get("tpsa", 0.0)) >= 90.0
        and float(compound.descriptors.get("logp", 0.0)) < -1.0
    )


def simulate_phase1_metabolites(
    compound: StandardizedCompound,
    *,
    max_generations: int = 1,
    max_metabolites: int = 6,
    min_probability: float = 0.15,
) -> list[SimulatedMetabolite]:
    """Generate deterministic, ranked Phase I metabolite candidates for an in-domain molecule."""
    if not (1 <= max_generations <= 2):
        raise ValueError("max_generations must be 1 or 2.")
    if max_metabolites < 1:
        raise ValueError("max_metabolites must be >= 1.")
    if not compound.applicability_domain.get("in_domain", True):
        return []

    parent_smiles = compound.canonical_smiles
    parent_ha = int(compound.descriptors.get("heavy_atoms", 0))
    min_non_alert_ha = max(3, math.ceil(0.35 * parent_ha))

    # Map canonical SMILES -> best tuple (probability, generation, rule, pathway, std_cmpd)
    best_by_smiles: dict[
        str, tuple[float, int, Phase1ReactionRule, tuple[str, ...], StandardizedCompound]
    ] = {}
    queue: deque[tuple[StandardizedCompound, int, float, tuple[str, ...]]] = deque(
        [(compound, 0, 1.0, ())]
    )

    while queue:
        current_cmpd, gen, prob_so_far, pathway = queue.popleft()
        if gen >= max_generations:
            continue

        skip_alcohol_ox = _is_polyol_or_sugar(current_cmpd)
        next_gen = gen + 1

        for rule in PHASE1_RULES:
            if rule.rule_id == "primary_alcohol_oxidation" and skip_alcohol_ox:
                continue

            child_prob = round(prob_so_far * rule.empirical_probability, 4)
            if child_prob < min_probability:
                continue

            for prod_set in rule.reaction.RunReactants((current_cmpd.mol,)):
                for prod_mol in prod_set:
                    try:
                        Chem.SanitizeMol(prod_mol)
                        raw_smiles = Chem.MolToSmiles(
                            prod_mol, isomericSmiles=True, canonical=True
                        )
                        if not raw_smiles:
                            continue
                        met_std = standardize_smiles(raw_smiles)
                    except Exception:
                        continue

                    met_smiles = met_std.canonical_smiles
                    if met_smiles == parent_smiles or met_smiles == current_cmpd.canonical_smiles:
                        continue
                    if not met_std.applicability_domain.get("in_domain", True):
                        continue

                    alerts = detect_bioactivation_alerts(met_std)
                    met_ha = int(met_std.descriptors.get("heavy_atoms", 0))
                    if met_ha < min_non_alert_ha and not alerts:
                        continue

                    new_pathway = pathway + (rule.rule_id,)
                    prev = best_by_smiles.get(met_smiles)
                    is_better = prev is None or (
                        (child_prob, -next_gen, -len(rule.rule_id))
                        > (prev[0], -prev[1], -len(prev[2].rule_id))
                    )
                    if is_better:
                        best_by_smiles[met_smiles] = (
                            child_prob,
                            next_gen,
                            rule,
                            new_pathway,
                            met_std,
                        )
                        if next_gen < max_generations:
                            queue.append((met_std, next_gen, child_prob, new_pathway))

    ranked = sorted(
        best_by_smiles.values(),
        key=lambda item: (
            -item[0],
            item[1],
            -int(item[4].descriptors.get("heavy_atoms", 0)),
            item[4].canonical_smiles,
        ),
    )[:max_metabolites]

    results: list[SimulatedMetabolite] = []
    for idx, (prob, gen, rule, pathway, met_std) in enumerate(ranked, start=1):
        met_name = f"{compound.name} [M{idx}: {rule.rule_id}]"
        named_std = StandardizedCompound(
            name=met_name,
            input_smiles=met_std.input_smiles,
            canonical_smiles=met_std.canonical_smiles,
            mol=met_std.mol,
            fingerprint=met_std.fingerprint,
            descriptors=dict(met_std.descriptors),
            applicability_domain=dict(met_std.applicability_domain),
        )
        results.append(
            SimulatedMetabolite(
                parent_name=compound.name,
                parent_smiles=parent_smiles,
                metabolite_name=met_name,
                canonical_smiles=named_std.canonical_smiles,
                rule_id=rule.rule_id,
                rule_name=rule.name,
                primary_enzymes=rule.primary_enzymes,
                generation=gen,
                formation_probability=prob,
                pathway=pathway,
                compound=named_std,
                data_status=rule.data_status,
            )
        )
    return results
