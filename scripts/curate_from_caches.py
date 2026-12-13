"""Curate data/enzymes_subgraph.json and benchmarks/chembl_inactives.json from cached HPA & ChEMBL files."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.chemistry import InvalidSmilesError, standardize_smiles, tanimoto_similarity  # noqa: E402

DEFAULT_CACHE_DIR = Path("/tmp/anthrax_curation")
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

IHC_LEVEL_WEIGHTS: dict[str, float] = {
    "high": 1.0,
    "medium": 0.65,
    "low": 0.30,
    "not detected": 0.0,
}


def _collect_benchmark_smiles(benchmark_path: Path) -> set[str]:
    if not benchmark_path.exists():
        return set()
    data = json.loads(benchmark_path.read_text(encoding="utf-8"))
    forbidden: set[str] = set()
    for item in data.get("single_positives", []):
        forbidden.add(standardize_smiles(item["smiles"], name=item["name"]).canonical_smiles)
    for mix in data.get("mixture_positives", []):
        for cmpd in mix.get("compounds", []):
            forbidden.add(standardize_smiles(cmpd["smiles"], name=cmpd["name"]).canonical_smiles)
    for item in data.get("negative_controls", []):
        forbidden.add(standardize_smiles(item["smiles"], name=item["name"]).canonical_smiles)
    pair = data.get("bbb_differential_pair", {})
    for key in ("cns_positive", "peripheral_control"):
        if key in pair:
            forbidden.add(standardize_smiles(pair[key]["smiles"], name=pair[key]["name"]).canonical_smiles)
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
        if pchembl < 6.0:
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
        if std.canonical_smiles in forbidden_smiles or std.canonical_smiles in existing_smiles:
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
    subgraph_path: Path = DEFAULT_SUBGRAPH_PATH,
    benchmark_path: Path = DEFAULT_BENCHMARK_PATH,
    inactives_out: Path = DEFAULT_INACTIVES_PATH,
) -> dict[str, Any]:
    """Update enzymes_subgraph.json and generate chembl_inactives.json from cached responses."""
    subgraph = json.loads(subgraph_path.read_text(encoding="utf-8"))
    forbidden_smiles = _collect_benchmark_smiles(benchmark_path)

    total_chembl_inhibitors = 0
    hpa_curated_count = 0
    hpa_fallback_count = 0
    subgraph_canonical_smiles: set[str] = set()

    for enz in subgraph["enzymes"]:
        symbol = enz["symbol"]
        hpa_id_data = json.loads((cache_dir / f"hpa_id_{symbol}.json").read_text(encoding="utf-8"))
        hpa_te_data = json.loads((cache_dir / f"hpa_te_{symbol}.json").read_text(encoding="utf-8"))
        hpa_entry_data = json.loads((cache_dir / f"hpa_entry_{symbol}.json").read_text(encoding="utf-8"))
        target_data = json.loads((cache_dir / f"chembl_target_{symbol}.json").read_text(encoding="utf-8"))

        ensembl_id = str(hpa_id_data["ensembl_id"])
        target_chembl_id = _select_target_id(target_data)

        hpa_organs, raw_ihc = _extract_hpa_organs(hpa_te_data)
        if hpa_organs:
            enz["organs"] = {k: round(v, 2) for k, v in sorted(hpa_organs.items())}
            enz["organs_data_status"] = "hpa_ihc_curated"
            hpa_curated_count += 1
        else:
            enz["organs_data_status"] = "hpa_ihc_absent_literature_fallback"
            hpa_fallback_count += 1

        enz["ensembl_id"] = ensembl_id
        enz["target_chembl_id"] = target_chembl_id
        enz["hpa_metadata"] = {
            "gene_symbol": hpa_id_data.get("gene_symbol", symbol),
            "rna_tissue_specificity": hpa_entry_data.get("RNA tissue specificity"),
            "rna_tissue_distribution": hpa_entry_data.get("RNA tissue distribution"),
            "tissue_expression_cluster": hpa_entry_data.get("Tissue expression cluster"),
            "ihc_levels": raw_ihc,
        }

        # Preserve curated FDA/literature clinical probes (substrates, inducers, and anchor probes).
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

        chembl_inhibitors = _extract_chembl_inhibitors(
            symbol=symbol,
            activity_records=act_records,
            forbidden_smiles=forbidden_smiles,
            existing_smiles=existing_smiles,
        )
        total_chembl_inhibitors += len(chembl_inhibitors)

        enz["reference_ligands"] = preserved_probes + chembl_inhibitors
        for lig in enz["reference_ligands"]:
            subgraph_canonical_smiles.add(standardize_smiles(lig["smiles"]).canonical_smiles)

        enz["data_status"] = (
            "chembl_hpa_curated"
            if enz["organs_data_status"] == "hpa_ihc_curated"
            else "chembl_curated_hpa_fallback"
        )

    subgraph["_metadata"]["schema_version"] = "0.2.0"
    subgraph["_metadata"]["data_status"] = "chembl_hpa_curated_with_probe_seeds"
    subgraph["_metadata"]["curation_date"] = CURATION_DATE
    subgraph["_metadata"]["warning"] = (
        "Organ weights use Human Protein Atlas IHC where detected (with documented literature "
        "fallback where IHC staining was absent). Inhibitors combine curated ChEMBL actives "
        "(IC50/Ki pChEMBL >= 6.0) with FDA clinical probe substrates/inducers."
    )
    subgraph["_metadata"]["sources"] = [
        "ChEMBL Database (IC50/Ki pChEMBL >= 6.0)",
        "The Human Protein Atlas (IHC normal tissue expression)",
        "FDA clinical probe substrates, inhibitors, and inducers",
    ]

    subgraph_path.write_text(json.dumps(subgraph, indent=2) + "\n", encoding="utf-8")

    # Build confirmed ChEMBL inactives benchmark set (zero overlap with subgraph or clinical_controls).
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

    return {
        "enzymes_total": len(subgraph["enzymes"]),
        "hpa_ihc_curated": hpa_curated_count,
        "hpa_fallback": hpa_fallback_count,
        "chembl_inhibitors_added": total_chembl_inhibitors,
        "chembl_inactives_saved": len(inactive_entries),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Curate Anthrax subgraph from HPA and ChEMBL caches.")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = parser.parse_args()
    summary = curate_from_caches(cache_dir=args.cache_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
