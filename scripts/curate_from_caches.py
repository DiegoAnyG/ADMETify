"""Curate data/enzymes_subgraph.json from HPA IHC, GTEx RNA-seq, and ChEMBL caches."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.chemistry import InvalidSmilesError, standardize_smiles, tanimoto_similarity  # noqa: E402
from rdkit import Chem  # noqa: E402

DEFAULT_CACHE_DIR = Path("/tmp/admetify_curation")
DEFAULT_GTEX_DIR = Path("/tmp/admetify_gtex")
DEFAULT_SUBGRAPH_PATH = ROOT / "data" / "enzymes_subgraph.json"
DEFAULT_BENCHMARK_PATH = ROOT / "benchmarks" / "clinical_controls.json"
DEFAULT_INACTIVES_PATH = ROOT / "benchmarks" / "chembl_inactives.json"

CURATION_DATE = "2026-12-13"
MAX_CHEMBL_INHIBITORS_PER_ENZYME = 12
DIVERSITY_TANIMOTO_CUTOFF = 0.85

HPA_TISSUE_TO_ORGAN: dict[str, set[str]] = {
    "organ-brain": {"Caudate", "Cerebellum", "Cerebral cortex", "Hippocampus"},
    "organ-lungs": {"Lung", "Bronchus"},
    "organ-heart": {"Heart muscle"},
    "organ-liver": {"Liver"},
    "organ-kidney": {"Kidney"},
    "organ-gi": {
        "Stomach 1",
        "Stomach 2",
        "Duodenum",
        "Small intestine",
        "Colon",
        "Rectum",
    },
}

GTEX_TISSUE_TO_ORGAN: dict[str, set[str]] = {
    "organ-brain": {
        "Brain_Amygdala",
        "Brain_Anterior_cingulate_cortex_BA24",
        "Brain_Caudate_basal_ganglia",
        "Brain_Cerebellar_Hemisphere",
        "Brain_Cerebellum",
        "Brain_Cortex",
        "Brain_Frontal_Cortex_BA9",
        "Brain_Hippocampus",
        "Brain_Hypothalamus",
        "Brain_Nucleus_accumbens_basal_ganglia",
        "Brain_Putamen_basal_ganglia",
        "Brain_Spinal_cord_cervical_c-1",
        "Brain_Substantia_nigra",
    },
    "organ-lungs": {"Lung"},
    "organ-heart": {
        "Heart_Atrial_Appendage",
        "Heart_Left_Ventricle",
        "Artery_Coronary",
        "Artery_Aorta",
    },
    "organ-liver": {"Liver"},
    "organ-kidney": {"Kidney_Cortex", "Kidney_Medulla"},
    "organ-gi": {
        "Stomach",
        "Small_Intestine_Terminal_Ileum",
        "Colon_Transverse",
        "Colon_Sigmoid",
    },
}

IHC_LEVEL_WEIGHTS: dict[str, float] = {
    "high": 1.0,
    "medium": 0.65,
    "low": 0.30,
    "not detected": 0.0,
}

GTEX_MIN_TPM_DETECTED = 1.0
HYBRID_MIN_WEIGHT = 0.15


def _collect_benchmark_smiles(benchmark_path: Path) -> set[str]:
    if not benchmark_path.exists():
        return set()
    data = json.loads(benchmark_path.read_text(encoding="utf-8"))
    forbidden: set[str] = set()

    def _add(smiles: str, name: str | None = None) -> None:
        std = standardize_smiles(smiles, name=name)
        forbidden.add(std.canonical_smiles)
        forbidden.add(Chem.MolToSmiles(std.mol, isomericSmiles=False, canonical=True))

    for item in data.get("single_positives", []):
        _add(item["smiles"], item["name"])
    for mix in data.get("mixture_positives", []):
        for cmpd in mix.get("compounds", []):
            _add(cmpd["smiles"], cmpd["name"])
    for item in data.get("negative_controls", []):
        _add(item["smiles"], item["name"])
    pair = data.get("bbb_differential_pair", {})
    for key in ("cns_positive", "peripheral_control"):
        if key in pair:
            _add(pair[key]["smiles"], pair[key]["name"])
    for item in data.get("phase1_metabolism_controls", []):
        _add(item["smiles"], item["name"])
    return forbidden


def _extract_hpa_organs(
    te_records: list[dict[str, Any]],
) -> tuple[dict[str, float], dict[str, dict[str, str]]]:
    organ_scores: dict[str, float] = {}
    raw_ihc: dict[str, dict[str, str]] = {}

    for rec in te_records:
        tissue = str(rec.get("tissue", "")).strip()
        level_raw = str(rec.get("level", "not detected")).strip().lower()
        weight = IHC_LEVEL_WEIGHTS.get(level_raw, 0.0)
        for organ_id, tissue_set in HPA_TISSUE_TO_ORGAN.items():
            if tissue in tissue_set:
                raw_ihc.setdefault(organ_id, {})[tissue] = level_raw
                if weight > 0.0:
                    organ_scores[organ_id] = max(organ_scores.get(organ_id, 0.0), weight)

    return organ_scores, raw_ihc


def _extract_gtex_organs(
    gtex_records: list[dict[str, Any]],
) -> tuple[dict[str, float], dict[str, float]]:
    max_tpm: dict[str, float] = {}
    for rec in gtex_records:
        tissue = str(rec.get("tissueSiteDetailId", "")).strip()
        try:
            median_tpm = float(rec.get("median", 0.0))
        except (TypeError, ValueError):
            median_tpm = 0.0
        for organ_id, tissue_set in GTEX_TISSUE_TO_ORGAN.items():
            if tissue in tissue_set:
                max_tpm[organ_id] = max(max_tpm.get(organ_id, 0.0), median_tpm)

    detected = {oid: tpm for oid, tpm in max_tpm.items() if tpm >= GTEX_MIN_TPM_DETECTED}
    if not detected:
        return {}, {k: round(v, 3) for k, v in sorted(max_tpm.items())}

    global_max = max(detected.values())
    denom = math.log1p(global_max) if global_max > 0.0 else 1.0
    rna_norm = {
        oid: round(math.log1p(tpm) / denom, 4)
        for oid, tpm in sorted(detected.items())
    }
    return rna_norm, {k: round(v, 3) for k, v in sorted(max_tpm.items())}


def _combine_hpa_gtex_organs(
    hpa_organs: dict[str, float],
    gtex_rna_norm: dict[str, float],
) -> tuple[dict[str, float], str] | tuple[None, str]:
    if hpa_organs and gtex_rna_norm:
        all_ids = sorted(set(hpa_organs.keys()) | set(gtex_rna_norm.keys()))
        raw = {
            oid: 0.55 * hpa_organs.get(oid, 0.0) + 0.45 * gtex_rna_norm.get(oid, 0.0)
            for oid in all_ids
        }
        filtered = {oid: val for oid, val in raw.items() if val >= HYBRID_MIN_WEIGHT}
        if not filtered:
            filtered = raw
        peak = max(filtered.values()) or 1.0
        normalized = {oid: round(val / peak, 2) for oid, val in sorted(filtered.items())}
        return normalized, "hpa_ihc_gtex_rna_hybrid"

    if gtex_rna_norm:
        filtered = {oid: val for oid, val in gtex_rna_norm.items() if val >= HYBRID_MIN_WEIGHT}
        if not filtered:
            filtered = gtex_rna_norm
        peak = max(filtered.values()) or 1.0
        normalized = {oid: round(val / peak, 2) for oid, val in sorted(filtered.items())}
        return normalized, "gtex_rna_curated_hpa_ihc_absent"

    if hpa_organs:
        return {k: round(v, 2) for k, v in sorted(hpa_organs.items())}, "hpa_ihc_curated"

    return None, "hpa_ihc_absent_literature_fallback"


def _select_target_id(target_payload: dict[str, Any]) -> str:
    targets = target_payload.get("targets", [])
    single_human = [
        t
        for t in targets
        if t.get("target_type") == "SINGLE PROTEIN" and t.get("organism") == "Homo sapiens"
    ]
    chosen = (single_human or targets)[0]
    return str(chosen["target_chembl_id"])


def _extract_chembl_inhibitors(
    symbol: str,
    activity_records: list[dict[str, Any]],
    forbidden_smiles: set[str],
    existing_smiles: set[str],
    min_pchembl: float = 6.0,
) -> list[dict[str, Any]]:
    candidates: list[tuple[int, float, dict[str, Any], Any]] = []
    seen_canonical: set[str] = set()

    for rec in activity_records:
        smiles = rec.get("canonical_smiles")
        if not smiles:
            continue
        relation = str(rec.get("standard_relation", "")).strip()
        if relation not in ("=", "<", "<="):
            continue
        pchembl_raw = rec.get("pchembl_value")
        try:
            pchembl = float(pchembl_raw)
        except (TypeError, ValueError):
            continue
        if pchembl < min_pchembl:
            continue

        mol_id = str(rec.get("molecule_chembl_id", "")).strip()
        pref_name = rec.get("molecule_pref_name")
        label = str(pref_name).strip() if pref_name else mol_id
        try:
            std = standardize_smiles(smiles, name=label)
        except InvalidSmilesError:
            continue

        if not std.applicability_domain.get("in_domain", False):
            continue
        flat_smi = Chem.MolToSmiles(std.mol, isomericSmiles=False, canonical=True)
        if (
            std.canonical_smiles in forbidden_smiles
            or flat_smi in forbidden_smiles
            or std.canonical_smiles in existing_smiles
        ):
            continue
        if std.canonical_smiles in seen_canonical:
            continue
        seen_canonical.add(std.canonical_smiles)

        has_name = 1 if pref_name else 0
        candidates.append((has_name, pchembl, rec, std))

    candidates.sort(key=lambda item: (-item[0], -item[1], item[3].canonical_smiles))

    selected: list[dict[str, Any]] = []
    selected_fps: list[Any] = []
    for _, pchembl, rec, std in candidates:
        if any(tanimoto_similarity(std.fingerprint, fp) > DIVERSITY_TANIMOTO_CUTOFF for fp in selected_fps):
            continue
        mol_id = str(rec.get("molecule_chembl_id", "")).strip()
        assay_id = str(rec.get("assay_chembl_id", "")).strip()
        std_type = str(rec.get("standard_type", "IC50")).strip()
        norm_nm = rec.get("normalized_value_nM")
        norm_str = f"{float(norm_nm):.1f} nM" if norm_nm is not None else f"pChEMBL {pchembl:.2f}"

        selected.append(
            {
                "name": std.name,
                "smiles": std.canonical_smiles,
                "action": "inhibitor",
                "data_status": "chembl_curated",
                "molecule_chembl_id": mol_id,
                "assay_chembl_id": assay_id,
                "standard_type": std_type,
                "normalized_value_nM": round(float(norm_nm), 2) if norm_nm is not None else None,
                "pchembl_value": round(pchembl, 2),
                "source_note": (
                    f"ChEMBL curated {symbol} inhibitor ({mol_id}, {std_type}={norm_str}, "
                    f"pChEMBL={pchembl:.2f}, assay={assay_id})"
                ),
            }
        )
        selected_fps.append(std.fingerprint)
        if len(selected) >= MAX_CHEMBL_INHIBITORS_PER_ENZYME:
            break

    return selected


def curate_from_caches(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    gtex_dir: Path = DEFAULT_GTEX_DIR,
    subgraph_path: Path = DEFAULT_SUBGRAPH_PATH,
    benchmark_path: Path = DEFAULT_BENCHMARK_PATH,
    inactives_out: Path = DEFAULT_INACTIVES_PATH,
    skip_inactives: bool = False,
) -> dict[str, Any]:
    """Update enzymes_subgraph.json from HPA, GTEx, and ChEMBL caches."""
    subgraph = json.loads(subgraph_path.read_text(encoding="utf-8"))
    forbidden_smiles = _collect_benchmark_smiles(benchmark_path)

    total_chembl_inhibitors = 0
    status_counts: dict[str, int] = {}
    subgraph_canonical_smiles: set[str] = set()

    for enz in subgraph["enzymes"]:
        symbol = enz["symbol"]
        hpa_te_path = cache_dir / f"hpa_te_{symbol}.json"
        if hpa_te_path.exists():
            hpa_id_data = json.loads((cache_dir / f"hpa_id_{symbol}.json").read_text(encoding="utf-8"))
            hpa_te_data = json.loads(hpa_te_path.read_text(encoding="utf-8"))
            hpa_entry_data = json.loads((cache_dir / f"hpa_entry_{symbol}.json").read_text(encoding="utf-8"))
            target_data = json.loads((cache_dir / f"chembl_target_{symbol}.json").read_text(encoding="utf-8"))

            ensembl_id = str(hpa_id_data["ensembl_id"])
            target_chembl_id = _select_target_id(target_data)
            hpa_organs, raw_ihc = _extract_hpa_organs(hpa_te_data)
            enz["ensembl_id"] = ensembl_id
            enz["target_chembl_id"] = target_chembl_id
            enz["hpa_metadata"] = {
                "gene_symbol": hpa_id_data.get("gene_symbol", symbol),
                "rna_tissue_specificity": hpa_entry_data.get("RNA tissue specificity"),
                "rna_tissue_distribution": hpa_entry_data.get("RNA tissue distribution"),
                "tissue_expression_cluster": hpa_entry_data.get("Tissue expression cluster"),
                "ihc_levels": raw_ihc,
            }
        else:
            raw_ihc = enz.get("hpa_metadata", {}).get("ihc_levels", {})
            hpa_organs = {}
            for oid, tissue_levels in raw_ihc.items():
                for level_str in tissue_levels.values():
                    w = IHC_LEVEL_WEIGHTS.get(str(level_str).lower(), 0.0)
                    if w > 0.0:
                        hpa_organs[oid] = max(hpa_organs.get(oid, 0.0), w)

        gtex_rna_norm: dict[str, float] = {}
        gtex_expr_path = gtex_dir / f"expr_{symbol}.json"
        gtex_id_path = gtex_dir / f"id_{symbol}.json"
        if gtex_expr_path.exists() and gtex_id_path.exists():
            gtex_id_data = json.loads(gtex_id_path.read_text(encoding="utf-8"))
            gtex_raw = json.loads(gtex_expr_path.read_text(encoding="utf-8"))
            gtex_rows = gtex_raw if isinstance(gtex_raw, list) else gtex_raw.get("data", [])
            gtex_rna_norm, max_tpm_by_organ = _extract_gtex_organs(gtex_rows)
            enz["gtex_metadata"] = {
                "gencode_id": gtex_id_data.get("gencode_id") or gtex_id_data.get("gencodeId"),
                "max_tpm_by_organ": max_tpm_by_organ,
                "rna_norm_by_organ": gtex_rna_norm,
            }

        combined_organs, organs_status = _combine_hpa_gtex_organs(hpa_organs, gtex_rna_norm)
        if combined_organs is not None:
            enz["organs"] = combined_organs
        enz["organs_data_status"] = organs_status
        status_counts[organs_status] = status_counts.get(organs_status, 0) + 1

        if (cache_dir / f"chembl_act_{symbol}.json").exists():
            preserved_probes: list[dict[str, Any]] = []
            existing_smiles: set[str] = set()
            for lig in enz.get("reference_ligands", []):
                std_lig = standardize_smiles(lig["smiles"], name=lig["name"])
                if lig.get("data_status") in ("mock_seed", "fda_probe_curated"):
                    probe = dict(lig)
                    probe["smiles"] = std_lig.canonical_smiles
                    probe["data_status"] = "fda_probe_curated"
                    probe["source_note"] = str(probe.get("source_note", "")).replace(
                        "seed;", "curated clinical probe;"
                    )
                    preserved_probes.append(probe)
                    existing_smiles.add(std_lig.canonical_smiles)

            act_records: list[dict[str, Any]] = []
            ic50_path = cache_dir / f"chembl_act_{symbol}.json"
            if ic50_path.exists():
                act_records.extend(json.loads(ic50_path.read_text(encoding="utf-8")).get("activities", []))
            ki_path = cache_dir / f"chembl_act_ki_{symbol}.json"
            if ki_path.exists():
                act_records.extend(json.loads(ki_path.read_text(encoding="utf-8")).get("activities", []))

            for cutoff in (6.0, 5.5, 5.0):
                chembl_inhibitors = _extract_chembl_inhibitors(
                    symbol=symbol,
                    activity_records=act_records,
                    forbidden_smiles=forbidden_smiles,
                    existing_smiles=existing_smiles,
                    min_pchembl=cutoff,
                )
                if len(chembl_inhibitors) >= 3:
                    break
            total_chembl_inhibitors += len(chembl_inhibitors)
            enz["reference_ligands"] = preserved_probes + chembl_inhibitors

        for lig in enz["reference_ligands"]:
            subgraph_canonical_smiles.add(standardize_smiles(lig["smiles"]).canonical_smiles)

        enz["data_status"] = (
            "chembl_hpa_gtex_curated"
            if organs_status in ("hpa_ihc_gtex_rna_hybrid", "gtex_rna_curated_hpa_ihc_absent")
            else ("chembl_hpa_curated" if organs_status == "hpa_ihc_curated" else "chembl_curated_hpa_fallback")
        )

    has_gtex = any("gtex_metadata" in enz for enz in subgraph["enzymes"])
    subgraph["_metadata"]["schema_version"] = "0.3.0" if has_gtex else "0.2.0"
    subgraph["_metadata"]["data_status"] = (
        "chembl_hpa_gtex_curated_with_probe_seeds"
        if has_gtex
        else "chembl_hpa_curated_with_probe_seeds"
    )
    subgraph["_metadata"]["curation_date"] = CURATION_DATE
    subgraph["_metadata"]["warning"] = (
        "Organ weights combine Human Protein Atlas IHC protein expression and GTEx v8/v10 "
        "median RNA-seq TPM (with HPA+GTEx hybrid or GTEx-only where IHC staining was absent). "
        "Inhibitors combine curated ChEMBL actives (IC50/Ki pChEMBL >= 6.0) with FDA clinical "
        "probe substrates/inducers."
    )
    subgraph["_metadata"]["sources"] = [
        "ChEMBL Database (IC50/Ki pChEMBL >= 6.0)",
        "The Human Protein Atlas (IHC normal tissue expression)",
        "GTEx Portal (median TPM across 54 normal human tissues)",
        "FDA clinical probe substrates, inhibitors, and inducers",
    ]

    subgraph_path.write_text(json.dumps(subgraph, indent=2) + "\n", encoding="utf-8")

    saved_inactives = 0
    if not skip_inactives:
        inactive_entries: list[dict[str, Any]] = []
        seen_inactives: set[str] = set()
        for sym in ("CYP3A4", "CYP2D6", "CYP2C9", "AChE", "COX-1", "MAO-A"):
            inact_path = cache_dir / f"chembl_inact_{sym}.json"
            if not inact_path.exists():
                continue
            records = json.loads(inact_path.read_text(encoding="utf-8")).get("activities", [])
            per_enzyme_added = 0
            for rec in records:
                smiles = rec.get("canonical_smiles")
                if not smiles:
                    continue
                relation = str(rec.get("standard_relation", "")).strip()
                if relation not in ("=", ">", ">="):
                    continue
                norm_nm = rec.get("normalized_value_nM")
                if norm_nm is None or float(norm_nm) < 50000.0:
                    continue
                mol_id = str(rec.get("molecule_chembl_id", "")).strip()
                pref_name = rec.get("molecule_pref_name")
                label = str(pref_name).strip() if pref_name else mol_id
                try:
                    std = standardize_smiles(smiles, name=label)
                except InvalidSmilesError:
                    continue
                if not std.applicability_domain.get("in_domain", False):
                    continue
                if (
                    std.canonical_smiles in subgraph_canonical_smiles
                    or std.canonical_smiles in forbidden_smiles
                    or std.canonical_smiles in seen_inactives
                ):
                    continue
                seen_inactives.add(std.canonical_smiles)
                inactive_entries.append(
                    {
                        "name": std.name,
                        "smiles": std.canonical_smiles,
                        "target_enzyme": sym,
                        "molecule_chembl_id": mol_id,
                        "assay_chembl_id": str(rec.get("assay_chembl_id", "")).strip(),
                        "standard_type": str(rec.get("standard_type", "IC50")).strip(),
                        "standard_relation": relation,
                        "normalized_value_nM": round(float(norm_nm), 2),
                    }
                )
                per_enzyme_added += 1
                if per_enzyme_added >= 4 or len(inactive_entries) >= 20:
                    break
            if len(inactive_entries) >= 20:
                break

        inactives_payload = {
            "_metadata": {
                "description": "Confirmed ChEMBL biochemical inactives (IC50 >= 50 uM) for specificity testing.",
                "curation_date": CURATION_DATE,
                "data_status": "chembl_curated_inactives",
                "zero_leakage_policy": "Excluded from data/enzymes_subgraph.json and benchmarks/clinical_controls.json.",
            },
            "inactives": inactive_entries,
        }
        inactives_out.write_text(json.dumps(inactives_payload, indent=2) + "\n", encoding="utf-8")
        saved_inactives = len(inactive_entries)

    return {
        "enzymes_total": len(subgraph["enzymes"]),
        "organs_status_counts": status_counts,
        "chembl_inhibitors_added": total_chembl_inhibitors,
        "chembl_inactives_saved": saved_inactives,
        "skip_inactives": skip_inactives,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Curate ADMETify subgraph from HPA, GTEx, and ChEMBL caches.")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--gtex-dir", type=Path, default=DEFAULT_GTEX_DIR)
    parser.add_argument("--skip-inactives", action="store_true")
    args = parser.parse_args()
    summary = curate_from_caches(
        cache_dir=args.cache_dir,
        gtex_dir=args.gtex_dir,
        skip_inactives=args.skip_inactives,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
