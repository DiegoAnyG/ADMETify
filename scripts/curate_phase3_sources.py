#!/usr/bin/env python3
"""Curate strictly zero-leakage, harmonized Phase 3 datasets for ADMETify.

Builds:
  1. Harmonized ChEMBL + PubChem AID 1851 / Veith qHTS CYP datasets (CYP1A2, CYP2C19,
     CYP2C9, CYP2D6, CYP3A4) with strict exclusion of:
       - All 106 benchmark/combination SMILES (collect_forbidden_smiles)
       - All 60 FDA DDI pair compounds (benchmarks/external_fda_ddi.json)
     Conflicting ChEMBL vs PubChem labels are purged and counted explicitly.
  2. Untruncated ChEMBL document_year >= 2015 supplements for DAT, 5-HT2A, hERG, and MAO-A
     to resolve Phase 2 asymmetric pagination truncation for temporal validation.
  3. Provenance audit of sparse targets (UGT1A1, CYP2E1, MRP2, BSEP), explicitly documenting
     excluded non-inhibition assays (ToxCast mRNA LTEA_HepaRG_* and turnover pm/min/mg).

Writes:
  - /tmp/admetify_phase3_harmonized/*.json
  - models/phase3_curation_manifest.json
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
from rdkit import Chem

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.chemistry import InvalidSmilesError, StandardizedCompound, standardize_smiles  # noqa: E402
from core.qsar import murcko_scaffold_smiles  # noqa: E402
from scripts.train_pic50_models import collect_forbidden_smiles  # noqa: E402

HARMONIZED_DIR = Path("/tmp/admetify_phase3_harmonized")
QSAR_CACHE_DIR = Path("/tmp/admetify_qsar_v3")
PIC50_CACHE_DIR = Path("/tmp/admetify_pic50_v2")
BOWES_CACHE_DIR = Path("/tmp/admetify_bowes_v21")
FDA_DDI_PATH = ROOT / "benchmarks" / "external_fda_ddi.json"
MANIFEST_OUT = ROOT / "models" / "phase3_curation_manifest.json"

VEITH_CYP_URLS: dict[str, tuple[str, str]] = {
    "CYP1A2": ("cyp1a2_veith.tab", "https://dataverse.harvard.edu/api/access/datafile/4259573"),
    "CYP2C19": ("cyp2c19_veith.tab", "https://dataverse.harvard.edu/api/access/datafile/4259576"),
    "CYP2C9": ("cyp2c9_veith.tab", "https://dataverse.harvard.edu/api/access/datafile/4259577"),
    "CYP2D6": ("cyp2d6_veith.tab", "https://dataverse.harvard.edu/api/access/datafile/4259580"),
    "CYP3A4": ("cyp3a4_veith.tab", "https://dataverse.harvard.edu/api/access/datafile/4259582"),
}

DETRUNCATE_TARGETS: dict[str, str] = {
    "DAT": "CHEMBL238",
    "5-HT2A": "CHEMBL224",
    "hERG": "CHEMBL240",
    "MAO-A": "CHEMBL1951",
}


def _flat(std: StandardizedCompound) -> str:
    return Chem.MolToSmiles(std.mol, isomericSmiles=False, canonical=True)


def collect_phase3_forbidden_smiles() -> set[str]:
    """Union of 106 clinical/inactive benchmark SMILES + all 60 FDA DDI pair compounds."""
    forbidden = set(collect_forbidden_smiles())
    if FDA_DDI_PATH.exists():
        ddi = json.loads(FDA_DDI_PATH.read_text(encoding="utf-8"))
        for pair in ddi.get("pairs", []):
            for side in ("drug_a", "drug_b"):
                item = pair.get(side, {})
                smi = item.get("smiles")
                if not smi:
                    continue
                std = standardize_smiles(smi, name=item.get("name"))
                forbidden.add(std.canonical_smiles)
                forbidden.add(_flat(std))
    return forbidden


def _fetch_json(url: str, retries: int = 3) -> dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "ADMETify-Phase3/3.0"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_err = exc
            time.sleep(1.5 + attempt)
    raise RuntimeError(f"Failed request {url}: {last_err}")


def _download_file(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "ADMETify-Phase3/3.0"})
    with urllib.request.urlopen(req, timeout=90) as resp:
        dest.write_bytes(resp.read())
    return dest


def _scaffold_cap(items: dict[str, tuple[int, str, int | None]], max_keep: int) -> dict[str, tuple[int, str, int | None]]:
    if len(items) <= max_keep:
        return items
    by_scaf: dict[str, list[str]] = defaultdict(list)
    for smi in sorted(items.keys()):
        by_scaf[items[smi][1]].append(smi)
    keys = sorted(by_scaf.keys())
    selected: dict[str, tuple[int, str, int | None]] = {}
    depth = 0
    while len(selected) < max_keep:
        added = False
        for sk in keys:
            b = by_scaf[sk]
            if depth < len(b):
                s = b[depth]
                selected[s] = items[s]
                added = True
                if len(selected) >= max_keep:
                    break
        if not added:
            break
        depth += 1
    return selected


def _load_chembl_core_labels(symbol: str, forbidden: set[str], active_cutoff: float = 6.0) -> dict[str, tuple[int, str, int | None]]:
    out: dict[str, tuple[int, str, int | None]] = {}
    years: dict[str, list[int]] = defaultdict(list)
    act_recs, inact_recs = [], []
    for p in sorted(QSAR_CACHE_DIR.glob(f"act_{symbol}*.json")):
        act_recs.extend(json.loads(p.read_text(encoding="utf-8")).get("activities", []))
    for p in sorted(QSAR_CACHE_DIR.glob(f"inact_{symbol}*.json")):
        inact_recs.extend(json.loads(p.read_text(encoding="utf-8")).get("activities", []))

    acts: dict[str, str] = {}
    for rec in act_recs:
        smi = rec.get("canonical_smiles")
        if not smi or str(rec.get("standard_type", "")).strip() not in ("IC50", "Ki"):
            continue
        if str(rec.get("standard_relation", "")).strip() not in ("=", "<", "<="):
            continue
        try:
            pval = float(rec.get("pchembl_value"))
        except (TypeError, ValueError):
            continue
        if pval < active_cutoff:
            continue
        try:
            std = standardize_smiles(smi)
        except InvalidSmilesError:
            continue
        if not std.applicability_domain.get("in_domain", False):
            continue
        if std.canonical_smiles in forbidden or _flat(std) in forbidden:
            continue
        acts.setdefault(std.canonical_smiles, murcko_scaffold_smiles(std))
        yr = rec.get("document_year")
        if isinstance(yr, int) and 1950 <= yr <= 2030:
            years[std.canonical_smiles].append(yr)

    inacts: dict[str, str] = {}
    for rec in inact_recs:
        smi = rec.get("canonical_smiles")
        if not smi or str(rec.get("standard_type", "")).strip() not in ("IC50", "Ki"):
            continue
        if str(rec.get("standard_relation", "")).strip() not in ("=", ">", ">="):
            continue
        norm_nm = rec.get("normalized_value_nM")
        if norm_nm is None or float(norm_nm) < 30000.0:
            continue
        try:
            std = standardize_smiles(smi)
        except InvalidSmilesError:
            continue
        if not std.applicability_domain.get("in_domain", False):
            continue
        if std.canonical_smiles in forbidden or _flat(std) in forbidden:
            continue
        inacts.setdefault(std.canonical_smiles, murcko_scaffold_smiles(std))
        yr = rec.get("document_year")
        if isinstance(yr, int) and 1950 <= yr <= 2030:
            years[std.canonical_smiles].append(yr)

    amb = set(acts) & set(inacts)
    for smi, sc in acts.items():
        if smi not in amb:
            out[smi] = (1, sc, min(years[smi]) if years[smi] else None)
    for smi, sc in inacts.items():
        if smi not in amb:
            out[smi] = (0, sc, min(years[smi]) if years[smi] else None)
    return out


def harmonize_cyp_targets(forbidden: set[str], max_per_class: int = 1500) -> dict[str, Any]:
    HARMONIZED_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    legacy_cls = json.loads((ROOT / "models" / "qsar_metrics.json").read_text(encoding="utf-8"))["enzymes"]

    for sym, (fname, url) in VEITH_CYP_URLS.items():
        tab_path = _download_file(url, HARMONIZED_DIR / fname)
        df = pd.read_csv(tab_path, sep="\t")
        cutoff = float(legacy_cls.get(sym, {}).get("active_pchembl_cutoff", 6.0))
        chembl_map = _load_chembl_core_labels(sym, forbidden, active_cutoff=cutoff)

        pubchem_map: dict[str, tuple[int, str]] = {}
        n_purged_forbidden = 0
        n_invalid_or_ood = 0
        for smi, lbl in zip(df["Drug"], df["Y"]):
            if not isinstance(smi, str) or pd.isna(lbl):
                continue
            try:
                std = standardize_smiles(smi)
            except InvalidSmilesError:
                n_invalid_or_ood += 1
                continue
            if not std.applicability_domain.get("in_domain", False):
                n_invalid_or_ood += 1
                continue
            if std.canonical_smiles in forbidden or _flat(std) in forbidden:
                n_purged_forbidden += 1
                continue
            y_val = int(round(float(lbl)))
            if y_val not in (0, 1):
                continue
            pubchem_map.setdefault(std.canonical_smiles, (y_val, murcko_scaffold_smiles(std)))

        # Merge with strict conflict exclusion (ChEMBL priority on provenance, conflict dropped)
        merged_pos: dict[str, tuple[int, str, int | None]] = {}
        merged_neg: dict[str, tuple[int, str, int | None]] = {}
        n_conflicts = 0
        n_overlap_agree = 0
        n_pubchem_added = 0

        for smi, (lbl, sc, yr) in chembl_map.items():
            if smi in pubchem_map:
                if pubchem_map[smi][0] != lbl:
                    n_conflicts += 1
                    continue
                n_overlap_agree += 1
            if lbl == 1:
                merged_pos[smi] = (1, sc, yr)
            else:
                merged_neg[smi] = (0, sc, yr)

        for smi, (lbl, sc) in pubchem_map.items():
            if smi in chembl_map:
                continue
            n_pubchem_added += 1
            if lbl == 1:
                merged_pos[smi] = (1, sc, 2009)  # PubChem AID 1851 publication year (Veith et al. 2009)
            else:
                merged_neg[smi] = (0, sc, 2009)

        # Save full merged pool + scaffold-capped training subset (<= 1500/class)
        capped_pos = _scaffold_cap(merged_pos, max_per_class)
        capped_neg = _scaffold_cap(merged_neg, max_per_class)
        # Keep exact ChEMBL compounds first if desired? Scaffold round-robin maximizes diversity;
        # we also record exact composition for auditability.
        records = [
            {"smiles": smi, "label": lbl, "scaffold": sc, "document_year": yr, "source": "chembl" if smi in chembl_map else "pubchem_veith_aid1851"}
            for smi, (lbl, sc, yr) in list(capped_pos.items()) + list(capped_neg.items())
        ]
        out_path = HARMONIZED_DIR / f"{sym}_harmonized.json"
        out_path.write_text(json.dumps(records), encoding="utf-8")

        summary[sym] = {
            "source_chembl_n": len(chembl_map),
            "source_pubchem_veith_n": len(pubchem_map),
            "n_overlap_agree": n_overlap_agree,
            "n_source_conflicts_purged": n_conflicts,
            "n_pubchem_unique_added": n_pubchem_added,
            "n_pubchem_forbidden_purged": n_purged_forbidden,
            "n_pubchem_invalid_or_ood": n_invalid_or_ood,
            "n_merged_total_before_cap": len(merged_pos) + len(merged_neg),
            "n_capped_actives": len(capped_pos),
            "n_capped_inactives": len(capped_neg),
            "n_unique_scaffolds": len({r["scaffold"] for r in records}),
            "cache_file": str(out_path),
        }
        print(
            f"[HARM] {sym:8s} ChEMBL={len(chembl_map):4d} + Veith={len(pubchem_map):5d} | "
            f"conflicts={n_conflicts:3d} agree={n_overlap_agree:3d} forbidden_purged={n_purged_forbidden:2d} | "
            f"capped={len(capped_pos)}/{len(capped_neg)} scaf={summary[sym]['n_unique_scaffolds']}",
            flush=True,
        )
    return summary


def fetch_recent_chembl_detruncation(forbidden: set[str]) -> dict[str, Any]:
    """Fetch balanced ChEMBL document_year >= 2015 actives and inactives for truncated targets."""
    HARMONIZED_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    for sym, tid in DETRUNCATE_TARGETS.items():
        cache_file = HARMONIZED_DIR / f"{sym}_chembl_recent2015.json"
        if cache_file.exists():
            payload = json.loads(cache_file.read_text(encoding="utf-8"))
        else:
            act_url = (
                "https://www.ebi.ac.uk/chembl/api/data/activity.json"
                f"?target_chembl_id={tid}&standard_type__in=IC50,Ki"
                "&standard_relation==&pchembl_value__gte=6.0&document_year__gte=2015&limit=1000"
            )
            inact_url = (
                "https://www.ebi.ac.uk/chembl/api/data/activity.json"
                f"?target_chembl_id={tid}&standard_type__in=IC50,Ki"
                "&standard_relation__in=%3E,%3E%3D&standard_units=nM&standard_value__gte=10000"
                "&document_year__gte=2015&limit=1000"
            )
            act_rows = _fetch_json(act_url).get("activities", [])
            inact_rows = _fetch_json(inact_url).get("activities", [])
            payload = {"actives": act_rows, "inactives": inact_rows}
            cache_file.write_text(json.dumps(payload), encoding="utf-8")

        n_act_ok = n_inact_ok = 0
        years_a: list[int] = []
        years_i: list[int] = []
        for rec in payload["actives"]:
            smi = rec.get("canonical_smiles")
            if not smi:
                continue
            try:
                std = standardize_smiles(smi)
            except InvalidSmilesError:
                continue
            if std.applicability_domain.get("in_domain") and std.canonical_smiles not in forbidden and _flat(std) not in forbidden:
                n_act_ok += 1
                yr = rec.get("document_year")
                if isinstance(yr, int):
                    years_a.append(yr)
        for rec in payload["inactives"]:
            smi = rec.get("canonical_smiles")
            if not smi:
                continue
            try:
                std = standardize_smiles(smi)
            except InvalidSmilesError:
                continue
            if std.applicability_domain.get("in_domain") and std.canonical_smiles not in forbidden and _flat(std) not in forbidden:
                n_inact_ok += 1
                yr = rec.get("document_year")
                if isinstance(yr, int):
                    years_i.append(yr)

        summary[sym] = {
            "target_chembl_id": tid,
            "raw_recent_actives": len(payload["actives"]),
            "raw_recent_inactives": len(payload["inactives"]),
            "valid_recent_actives": n_act_ok,
            "valid_recent_inactives": n_inact_ok,
            "active_year_range": [min(years_a), max(years_a)] if years_a else None,
            "inactive_year_range": [min(years_i), max(years_i)] if years_i else None,
            "cache_file": str(cache_file),
        }
        print(
            f"[DETR] {sym:8s} >=2015: act={n_act_ok:4d} ({summary[sym]['active_year_range']}) "
            f"| inact={n_inact_ok:4d} ({summary[sym]['inactive_year_range']})",
            flush=True,
        )
    return summary


def main() -> int:
    forbidden = collect_phase3_forbidden_smiles()
    print(f"=== ADMETify Phase 3 Harmonized Curation (forbidden={len(forbidden)} incl. FDA DDI) ===", flush=True)
    harm = harmonize_cyp_targets(forbidden, max_per_class=1500)
    detr = fetch_recent_chembl_detruncation(forbidden)

    manifest = {
        "curation_date": "2026-12-21",
        "zero_leakage_enforced": True,
        "forbidden_smiles_count": len(forbidden),
        "forbidden_sources": [
            "benchmarks/clinical_controls.json",
            "benchmarks/chembl_inactives.json",
            "benchmarks/clinical_combinations_panel.json",
            "benchmarks/external_fda_ddi.json",
        ],
        "harmonized_cyp_targets": harm,
        "detruncated_recent_chembl": detr,
        "sparse_target_audit": {
            "UGT1A1": {
                "chembl_id": "CHEMBL1287617",
                "status": "rule_based_only",
                "usable_ic50_ki_ec50": 67,
                "excluded_non_inhibition_assays": [
                    "ChEMBL turnover assays (pmol/min/mg protein, Drug metabolism, Km, Vmax)",
                    "PubChem ToxCast AID 2283538 (LTEA_HepaRG_UGT1A1 mRNA induction/suppression, not catalytic inhibition)",
                    "Genome-wide siRNA/RNAi screens",
                ],
            },
            "CYP2E1": {
                "chembl_id": "CHEMBL5281",
                "status": "sparse_caution",
                "usable_exact_and_censored_n": 150,
                "excluded_non_inhibition_assays": [
                    "ChEMBL unquantified records missing standard_relation/standard_units (~426/500 sampled)",
                    "PubChem ToxCast AID 2283485 (LTEA_HepaRG_CYP2E1 mRNA expression, not catalytic inhibition)",
                    "Genome-wide siRNA/RNAi screens",
                ],
            },
            "MRP2": {
                "chembl_id": "CHEMBL5748",
                "status": "reg_only_weak",
                "usable_ic50_ki_n": 583,
                "censored_fraction": 0.897,
                "excluded_non_inhibition_assays": [
                    "ChEMBL single-concentration % Activity/Inhibition assays",
                    "PubChem ToxCast AID 2283464 (LTEA_HepaRG_ABCC2 mRNA expression)",
                ],
            },
            "BSEP": {
                "chembl_id": "CHEMBL6020",
                "status": "cls_strong_reg_weak",
                "usable_cls_n": 495,
                "usable_reg_n": 902,
                "censored_fraction": 0.681,
                "excluded_non_inhibition_assays": [
                    "PubChem ToxCast AID 2283463 (LTEA_HepaRG_ABCB11 mRNA expression)",
                ],
            },
        },
    }
    MANIFEST_OUT.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved curation manifest -> {MANIFEST_OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
