"""Rule-based human Phase I & II biotransformation simulator using RDKit SMARTS."""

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
MAX_PHASE2_ATTENUATION = 0.35
PHASE2_SATURATION_KM_MG = 1000.0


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


@dataclass(frozen=True)
class Phase2ConjugationRule:
    """Definition of a deterministic Phase II detoxification / conjugation pathway."""

    rule_id: str
    name: str
    smarts: str
    pattern: Chem.Mol
    primary_enzymes: tuple[str, ...]
    conjugation_type: str
    detoxification_factor: float
    is_saturable: bool
    is_potentially_reactive_conjugate: bool
    mechanism_note: str
    literature_reference: str
    data_status: str = "literature_phase2_smarts"


@dataclass(frozen=True)
class Phase2ConjugationProfile:
    """Matched Phase II conjugation pathways and net bioactivation retention factor."""

    canonical_smiles: str
    matched_rules: tuple[Phase2ConjugationRule, ...]
    primary_enzymes: tuple[str, ...]
    impaired_enzymes: tuple[str, ...]
    raw_detoxification_capacity: float
    capped_detoxification_capacity: float
    retention_factor: float
    data_status: str = "literature_phase2_smarts"

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary without RDKit C++ objects."""
        return {
            "canonical_smiles": self.canonical_smiles,
            "matched_rule_ids": [r.rule_id for r in self.matched_rules],
            "matched_pathways": [
                {
                    "rule_id": r.rule_id,
                    "name": r.name,
                    "conjugation_type": r.conjugation_type,
                    "primary_enzymes": list(r.primary_enzymes),
                    "detoxification_factor": r.detoxification_factor,
                    "is_saturable": r.is_saturable,
                    "is_potentially_reactive_conjugate": r.is_potentially_reactive_conjugate,
                    "mechanism_note": r.mechanism_note,
                    "literature_reference": r.literature_reference,
                }
                for r in self.matched_rules
            ],
            "primary_enzymes": list(self.primary_enzymes),
            "impaired_enzymes": list(self.impaired_enzymes),
            "raw_detoxification_capacity": round(self.raw_detoxification_capacity, 4),
            "capped_detoxification_capacity": round(self.capped_detoxification_capacity, 4),
            "retention_factor": round(self.retention_factor, 4),
            "data_status": self.data_status,
        }


def _compile_phase2_rule(
    *,
    rule_id: str,
    name: str,
    smarts: str,
    primary_enzymes: tuple[str, ...],
    conjugation_type: str,
    detoxification_factor: float,
    is_saturable: bool,
    is_potentially_reactive_conjugate: bool,
    mechanism_note: str,
    literature_reference: str,
) -> Phase2ConjugationRule:
    pattern = Chem.MolFromSmarts(smarts)
    if pattern is None:
        raise ValueError(f"Invalid SMARTS pattern for Phase II rule {rule_id!r}: {smarts!r}")
    return Phase2ConjugationRule(
        rule_id=rule_id,
        name=name,
        smarts=smarts,
        pattern=pattern,
        primary_enzymes=primary_enzymes,
        conjugation_type=conjugation_type,
        detoxification_factor=float(detoxification_factor),
        is_saturable=is_saturable,
        is_potentially_reactive_conjugate=is_potentially_reactive_conjugate,
        mechanism_note=mechanism_note,
        literature_reference=literature_reference,
    )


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
        empirical_probability=0.15,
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


PHASE2_RULES: tuple[Phase2ConjugationRule, ...] = (
    _compile_phase2_rule(
        rule_id="phenol_o_glucuronidation",
        name="Phenolic O-glucuronidation",
        smarts="[c][OX2H1]",
        primary_enzymes=("UGT1A1", "UGT1A9", "UGT2B7"),
        conjugation_type="glucuronidation",
        detoxification_factor=0.25,
        is_saturable=False,
        is_potentially_reactive_conjugate=False,
        mechanism_note=(
            "UGT-catalyzed conjugation of phenolic hydroxyls accelerates hydrophilic renal/biliary "
            "clearance and competes with CYP-mediated bioactivation."
        ),
        literature_reference="Guillemette (2003) Pharmacogenomics J.; Ridder & Wagener (2008)",
    ),
    _compile_phase2_rule(
        rule_id="phenol_o_sulfation",
        name="Phenolic O-sulfation",
        smarts="[c][OX2H1]",
        primary_enzymes=("SULT1A1",),
        conjugation_type="sulfation",
        detoxification_factor=0.20,
        is_saturable=True,
        is_potentially_reactive_conjugate=False,
        mechanism_note=(
            "High-affinity, PAPS-limited sulfonation detoxifies phenols at therapeutic exposure "
            "before saturating at high doses."
        ),
        literature_reference="Gamage et al. (2006) Toxicol. Sci.; Ridder & Wagener (2008)",
    ),
    _compile_phase2_rule(
        rule_id="carboxylic_acid_acyl_glucuronidation",
        name="Carboxylic acid acyl glucuronidation",
        smarts="[CX3](=O)[OX2H1]",
        primary_enzymes=("UGT1A9", "UGT2B7"),
        conjugation_type="glucuronidation",
        detoxification_factor=0.20,
        is_saturable=False,
        is_potentially_reactive_conjugate=True,
        mechanism_note=(
            "Carboxylate glucuronidation promotes clearance, though reactive acyl glucuronides can "
            "undergo acyl migration and protein transacylation."
        ),
        literature_reference="Shipkova et al. (2003) Clin. Chem.; Regan et al. (2010)",
    ),
    _compile_phase2_rule(
        rule_id="aliphatic_alcohol_o_glucuronidation",
        name="Aliphatic alcohol O-glucuronidation",
        smarts="[CX4][OX2H1]",
        primary_enzymes=("UGT2B7", "UGT1A9"),
        conjugation_type="glucuronidation",
        detoxification_factor=0.20,
        is_saturable=False,
        is_potentially_reactive_conjugate=False,
        mechanism_note="Secondary/primary aliphatic alcohol glucuronidation aids biliary and renal clearance.",
        literature_reference="Ridder & Wagener (2008) ChemMedChem (SyGMa)",
    ),
    _compile_phase2_rule(
        rule_id="amine_n_acetylation",
        name="Arylamine / hydrazide N-acetylation",
        smarts="[$([NX3;H2][c]),$([NX3;H2][NX3;H1][CX3]=O)]",
        primary_enzymes=("NAT1", "NAT2"),
        conjugation_type="acetylation",
        detoxification_factor=0.18,
        is_saturable=False,
        is_potentially_reactive_conjugate=False,
        mechanism_note=(
            "NAT1/NAT2 acetylation reduces free primary arylamine/hydrazide availability for "
            "CYP-mediated N-hydroxylation."
        ),
        literature_reference="Hein (2002) Mutat. Res.; Ridder & Wagener (2008)",
    ),
    _compile_phase2_rule(
        rule_id="gsh_electrophile_trapping",
        name="Glutathione (GSH) soft-electrophile trapping",
        smarts="[$([#6]=[#6]-[CX3]=O),$([NX2]=[C]1[C]=[C][C](=[OX1])[C]=[C]1),$([OX2,NX3]1[#6][#6]1)]",
        primary_enzymes=("GSTA1", "GSTM1", "GSTP1"),
        conjugation_type="gsh_trapping",
        detoxification_factor=0.15,
        is_saturable=True,
        is_potentially_reactive_conjugate=False,
        mechanism_note=(
            "GST-mediated glutathione conjugation scavenges Michael acceptors, quinoneimines, and "
            "epoxides until intracellular GSH reserves are depleted."
        ),
        literature_reference="Hayes et al. (2005) Annu. Rev. Pharmacol. Toxicol.; Kalgutkar et al. (2005)",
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


def assess_phase2_conjugation(
    compound: StandardizedCompound,
    inhibited_enzymes: dict[str, float] | None = None,
    capacity_scale: float = 1.0,
    dose_mg: float | None = None,
) -> Phase2ConjugationProfile:
    """Assess Phase II conjugation capacity and bioactivation attenuation for an in-domain molecule."""
    if not compound.applicability_domain.get("in_domain", True):
        return Phase2ConjugationProfile(
            canonical_smiles=compound.canonical_smiles,
            matched_rules=(),
            primary_enzymes=(),
            impaired_enzymes=(),
            raw_detoxification_capacity=0.0,
            capped_detoxification_capacity=0.0,
            retention_factor=1.0,
        )

    skip_aliphatic_oh = _is_polyol_or_sugar(compound)
    inhibited = inhibited_enzymes or {}
    matched: list[Phase2ConjugationRule] = []
    enzymes_seen: list[str] = []
    impaired_seen: list[str] = []
    survival = 1.0
    has_dose = dose_mg is not None and float(dose_mg) > 0.0
    unsat = (
        1.0 / (1.0 + float(dose_mg) / PHASE2_SATURATION_KM_MG)
        if has_dose
        else None
    )

    for rule in PHASE2_RULES:
        if rule.rule_id == "aliphatic_alcohol_o_glucuronidation" and skip_aliphatic_oh:
            continue
        if not compound.mol.HasSubstructMatch(rule.pattern):
            continue

        matched.append(rule)
        for enz in rule.primary_enzymes:
            if enz not in enzymes_seen:
                enzymes_seen.append(enz)

        inh_vals = [float(inhibited[enz]) for enz in rule.primary_enzymes if enz in inhibited]
        if inh_vals:
            max_inh = max(0.0, min(1.0, max(inh_vals)))
            eff = rule.detoxification_factor * (1.0 - max_inh)
            for enz in rule.primary_enzymes:
                if enz in inhibited and enz not in impaired_seen:
                    impaired_seen.append(enz)
        else:
            eff = rule.detoxification_factor

        if unsat is not None:
            dose_mult = 1.60 * unsat if rule.is_saturable else 1.40 * (0.45 + 0.55 * unsat)
            eff = max(0.0, min(1.0, eff * dose_mult))

        survival *= 1.0 - max(0.0, min(1.0, eff))

    raw_capacity = max(0.0, min(1.0, 1.0 - survival))
    scale = max(0.0, min(1.0, float(capacity_scale)))
    effective_max_attenuation = (
        0.65 * unsat + 0.25 * (1.0 - unsat)
        if unsat is not None
        else MAX_PHASE2_ATTENUATION
    )
    capped_capacity = min(effective_max_attenuation, raw_capacity) * scale
    retention = max(0.0, min(1.0, 1.0 - capped_capacity))

    return Phase2ConjugationProfile(
        canonical_smiles=compound.canonical_smiles,
        matched_rules=tuple(matched),
        primary_enzymes=tuple(enzymes_seen),
        impaired_enzymes=tuple(impaired_seen),
        raw_detoxification_capacity=round(raw_capacity, 4),
        capped_detoxification_capacity=round(capped_capacity, 4),
        retention_factor=round(retention, 4),
    )
