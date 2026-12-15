#!/usr/bin/env python3
"""Curate 20 Bowes et al. (2012) safety pharmacology targets into data/enzymes_subgraph.json.

Fetches real GTEx v8 median RNA-seq TPM (54 tissues), Human Protein Atlas metadata,
and ChEMBL IC50/Ki bioactivities (strictly zero-leakage against all benchmarks and the
22-regimen clinical combinations panel), preserving the original 15 core targets intact.
"""

from __future__ import annotations

import json
import math
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from rdkit import Chem

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.chemistry import InvalidSmilesError, standardize_smiles, tanimoto_similarity  # noqa: E402
from scripts.curate_from_caches import (  # noqa: E402
    DIVERSITY_TANIMOTO_CUTOFF,
    GTEX_MIN_TPM_DETECTED,
    GTEX_TISSUE_TO_ORGAN,
    HYBRID_MIN_WEIGHT,
    MAX_CHEMBL_INHIBITORS_PER_ENZYME,
    _extract_gtex_organs,
)
from scripts.train_pic50_models import collect_forbidden_smiles  # noqa: E402

CACHE_DIR = Path("/tmp/admetify_bowes_v21")
PIC50_CACHE_DIR = Path("/tmp/admetify_pic50_v2")
SUBGRAPH_PATH = ROOT / "data" / "enzymes_subgraph.json"
CURATION_DATE = "2026-12-15"

# 20 Bowes et al. (2012) Nat. Rev. Drug Discov. 11:909-922 safety pharmacology & FDA ITC targets
# verified for high ChEMBL IC50/Ki active + inactive coverage and human single-protein mapping.
BOWES_TARGETS: list[dict[str, str]] = [
    {
        "symbol": "BCRP",
        "name": "Breast cancer resistance protein (ABCG2)",
        "uniprot_id": "Q9UNQ0",
        "ensembl_id": "ENSG00000118777",
        "target_chembl_id": "CHEMBL5393",
        "role": "biotransformation",
        "hazard_class": "hepatic_intestinal_efflux_transporter",
    },
    {
        "symbol": "MRP2",
        "name": "Multidrug resistance-associated protein 2 (ABCC2)",
        "uniprot_id": "Q92887",
        "ensembl_id": "ENSG00000023839",
        "target_chembl_id": "CHEMBL5748",
        "role": "toxicity_target",
        "hazard_class": "canalicular_cholestasis_transporter",
    },
    {
        "symbol": "Cav1.2",
        "name": "Voltage-gated L-type calcium channel Cav1.2 (CACNA1C)",
        "uniprot_id": "Q13936",
        "ensembl_id": "ENSG00000151067",
        "target_chembl_id": "CHEMBL1940",
        "role": "toxicity_target",
        "hazard_class": "cardiac_cipa_ion_channel",
    },
    {
        "symbol": "Nav1.5",
        "name": "Cardiac voltage-gated sodium channel Nav1.5 (SCN5A)",
        "uniprot_id": "Q14524",
        "ensembl_id": "ENSG00000183873",
        "target_chembl_id": "CHEMBL1980",
        "role": "toxicity_target",
        "hazard_class": "cardiac_cipa_ion_channel",
    },
    {
        "symbol": "5-HT2B",
        "name": "Serotonin 5-HT2B receptor (HTR2B)",
        "uniprot_id": "P41595",
        "ensembl_id": "ENSG00000135914",
        "target_chembl_id": "CHEMBL1833",
        "role": "toxicity_target",
        "hazard_class": "cardiac_valvulopathy_gpcr",
    },
    {
        "symbol": "5-HT2A",
        "name": "Serotonin 5-HT2A receptor (HTR2A)",
        "uniprot_id": "P28223",
        "ensembl_id": "ENSG00000102468",
        "target_chembl_id": "CHEMBL224",
        "role": "toxicity_target",
        "hazard_class": "cns_serotonergic_gpcr",
    },
    {
        "symbol": "ADRA1A",
        "name": "Alpha-1A adrenergic receptor (ADRA1A)",
        "uniprot_id": "P35348",
        "ensembl_id": "ENSG00000120907",
        "target_chembl_id": "CHEMBL229",
        "role": "toxicity_target",
        "hazard_class": "cardiovascular_adrenergic_gpcr",
    },
    {
        "symbol": "ADRB1",
        "name": "Beta-1 adrenergic receptor (ADRB1)",
        "uniprot_id": "P08588",
        "ensembl_id": "ENSG00000043591",
        "target_chembl_id": "CHEMBL213",
        "role": "toxicity_target",
        "hazard_class": "cardiovascular_adrenergic_gpcr",
    },
    {
        "symbol": "ADRB2",
        "name": "Beta-2 adrenergic receptor (ADRB2)",
        "uniprot_id": "P07550",
        "ensembl_id": "ENSG00000169252",
        "target_chembl_id": "CHEMBL210",
        "role": "toxicity_target",
        "hazard_class": "pulmonary_cardiovascular_gpcr",
    },
    {
        "symbol": "PDE3A",
        "name": "cGMP-inhibited 3',5'-cyclic phosphodiesterase 3A (PDE3A)",
        "uniprot_id": "Q14432",
        "ensembl_id": "ENSG00000172572",
        "target_chembl_id": "CHEMBL241",
        "role": "toxicity_target",
        "hazard_class": "cardiac_inotropic_enzyme",
    },
    {
        "symbol": "nAChR-a7",
        "name": "Neuronal nicotinic acetylcholine receptor alpha-7 (CHRNA7)",
        "uniprot_id": "P36544",
        "ensembl_id": "ENSG00000175344",
        "target_chembl_id": "CHEMBL2492",
        "role": "toxicity_target",
        "hazard_class": "cns_nicotinic_ion_channel",
    },
    {
        "symbol": "M1",
        "name": "Muscarinic acetylcholine receptor M1 (CHRM1)",
        "uniprot_id": "P11229",
        "ensembl_id": "ENSG00000168539",
        "target_chembl_id": "CHEMBL216",
        "role": "toxicity_target",
        "hazard_class": "cns_anticholinergic_gpcr",
    },
    {
        "symbol": "M3",
        "name": "Muscarinic acetylcholine receptor M3 (CHRM3)",
        "uniprot_id": "P20309",
        "ensembl_id": "ENSG00000133019",
        "target_chembl_id": "CHEMBL245",
        "role": "toxicity_target",
        "hazard_class": "gi_pulmonary_anticholinergic_gpcr",
    },
    {
        "symbol": "H1",
        "name": "Histamine H1 receptor (HRH1)",
        "uniprot_id": "P35367",
        "ensembl_id": "ENSG00000196639",
        "target_chembl_id": "CHEMBL231",
        "role": "toxicity_target",
        "hazard_class": "cns_sedation_gpcr",
    },
    {
        "symbol": "D2",
        "name": "Dopamine D2 receptor (DRD2)",
        "uniprot_id": "P14416",
        "ensembl_id": "ENSG00000149295",
        "target_chembl_id": "CHEMBL217",
        "role": "toxicity_target",
        "hazard_class": "cns_dopaminergic_gpcr",
    },
    {
        "symbol": "MOR",
        "name": "Mu-type opioid receptor (OPRM1)",
        "uniprot_id": "P35372",
        "ensembl_id": "ENSG00000112038",
        "target_chembl_id": "CHEMBL233",
        "role": "toxicity_target",
        "hazard_class": "cns_respiratory_opioid_gpcr",
    },
    {
        "symbol": "SERT",
        "name": "Sodium-dependent serotonin transporter (SLC6A4)",
        "uniprot_id": "P31645",
        "ensembl_id": "ENSG00000108576",
        "target_chembl_id": "CHEMBL228",
        "role": "toxicity_target",
        "hazard_class": "cns_monoamine_transporter",
    },
    {
        "symbol": "DAT",
        "name": "Sodium-dependent dopamine transporter (SLC6A3)",
        "uniprot_id": "Q01959",
        "ensembl_id": "ENSG00000142319",
        "target_chembl_id": "CHEMBL238",
        "role": "toxicity_target",
        "hazard_class": "cns_monoamine_transporter",
    },
    {
        "symbol": "NET",
        "name": "Sodium-dependent noradrenaline transporter (SLC6A2)",
        "uniprot_id": "P23975",
        "ensembl_id": "ENSG00000103546",
        "target_chembl_id": "CHEMBL222",
        "role": "toxicity_target",
        "hazard_class": "cv_cns_monoamine_transporter",
    },
    {
        "symbol": "MAO-B",
        "name": "Amine oxidase [flavin-containing] B (MAOB)",
        "uniprot_id": "P27338",
        "ensembl_id": "ENSG00000069535",
        "target_chembl_id": "CHEMBL2039",
        "role": "toxicity_target",
        "hazard_class": "cns_hepatic_monoamine_enzyme",
    },
]

# Fallback basal organ expression only if GTEx median TPM < 1.0 across all 54 tissues
# (e.g., low-bulk-RNA neuronal receptors like OPRM1 / SLC6A3 / CHRNA7 in specific nuclei).
NEURONAL_LOW_TPM_FALLBACK: dict[str, dict[str, float]] = {
    "MOR": {"organ-brain": 1.0, "organ-gi": 0.45, "organ-lungs": 0.40},
    "DAT": {"organ-brain": 1.0, "organ-heart": 0.35},
    "NET": {"organ-brain": 1.0, "organ-heart": 0.70},
    "nAChR-a7": {"organ-brain": 1.0, "organ-lungs": 0.35},
    "SERT": {"organ-brain": 1.0, "organ-gi": 0.85, "organ-lungs": 0.65},
    "D2": {"organ-brain": 1.0},
    "5-HT2B": {"organ-heart": 1.0, "organ-lungs": 0.55, "organ-gi": 0.65},
    "ADRA1A": {"organ-heart": 1.0, "organ-brain": 0.50, "organ-liver": 0.40},
}


def _fetch_json(url: str, retries: int = 3, timeout: int = 40) -> dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"Accept": "application/json", "User-Agent": "ADMETify-Bowes/2.1"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_err = exc
            time.sleep(1.5 + attempt * 1.5)
    raise RuntimeError(f"Failed request {url}: {last_err}")


def fetch_target_assets(spec: dict[str, str]) -> dict[str, Any]:
    symbol = spec["symbol"]
    tid = spec["target_chembl_id"]
    ensg = spec["ensembl_id"]
    tdir = CACHE_DIR / symbol
    tdir.mkdir(parents=True, exist_ok=True)
    PIC50_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. HPA JSON metadata
    hpa_path = tdir / "hpa.json"
    if hpa_path.exists():
        hpa = json.loads(hpa_path.read_text(encoding="utf-8"))
    else:
        try:
            hpa = _fetch_json(f"https://www.proteinatlas.org/{ensg}.json", timeout=25)
        except Exception:
            hpa = {}
        hpa_path.write_text(json.dumps(hpa), encoding="utf-8")

    # 2. GTEx v8 54-tissue median TPM
    gtex_path = tdir / "gtex.json"
    if gtex_path.exists():
        gtex_payload = json.loads(gtex_path.read_text(encoding="utf-8"))
    else:
        gene_info = _fetch_json(
            f"https://gtexportal.org/api/v2/reference/gene?geneId={ensg}", timeout=25
        )
        gencode_id = gene_info["data"][0]["gencodeId"]
        exp = _fetch_json(
            f"https://gtexportal.org/api/v2/expression/medianGeneExpression"
            f"?gencodeId={gencode_id}&datasetId=gtex_v8",
            timeout=25,
        )
        gtex_payload = {"gencode_id": gencode_id, "data": exp.get("data", [])}
        gtex_path.write_text(json.dumps(gtex_payload), encoding="utf-8")

    # 3. ChEMBL exact pChEMBL records (up to 2,000 records = 2 pages)
    act_path = PIC50_CACHE_DIR / f"{symbol}_act_3k.json"
    if act_path.exists():
        act_rows = json.loads(act_path.read_text(encoding="utf-8"))
    else:
        act_rows = []
        for page in range(2):
            offset = page * 1000
            url = (
                "https://www.ebi.ac.uk/chembl/api/data/activity.json"
                f"?target_chembl_id={tid}&standard_type__in=IC50,Ki"
                f"&standard_relation==&pchembl_value__isnull=false&limit=1000&offset={offset}"
            )
            payload = _fetch_json(url, timeout=45)
            batch = payload.get("activities", [])
            act_rows.extend(batch)
            if not payload.get("page_meta", {}).get("next") or len(batch) < 1000:
                break
        act_path.write_text(json.dumps(act_rows), encoding="utf-8")

    # 4. ChEMBL right-censored >= 30 uM inactives (for pIC50 regressor)
    inact30_path = PIC50_CACHE_DIR / f"{symbol}_inact_1k.json"
    if inact30_path.exists():
        inact30_rows = json.loads(inact30_path.read_text(encoding="utf-8"))
    else:
        url30 = (
            "https://www.ebi.ac.uk/chembl/api/data/activity.json"
            f"?target_chembl_id={tid}&standard_type__in=IC50,Ki"
            "&standard_relation__in=%3E,%3E%3D&standard_units=nM&standard_value__gte=30000&limit=1000"
        )
        inact30_rows = _fetch_json(url30, timeout=45).get("activities", [])
        inact30_path.write_text(json.dumps(inact30_rows), encoding="utf-8")

    # 5. ChEMBL >= 10 uM inactives (for binary QSAR classifier negative class, Bowes 10 uM cutoff)
    inact10_path = tdir / "inact_10uM.json"
    if inact10_path.exists():
        inact10_rows = json.loads(inact10_path.read_text(encoding="utf-8"))
    else:
        url10 = (
            "https://www.ebi.ac.uk/chembl/api/data/activity.json"
            f"?target_chembl_id={tid}&standard_type__in=IC50,Ki"
            "&standard_units=nM&standard_value__gte=10000&limit=1000"
        )
        inact10_rows = _fetch_json(url10, timeout=45).get("activities", [])
        inact10_path.write_text(json.dumps(inact10_rows), encoding="utf-8")

    return {
        "spec": spec,
        "hpa": hpa,
        "gtex": gtex_payload,
        "act_rows": act_rows,
        "inact30_rows": inact30_rows,
        "inact10_rows": inact10_rows,
    }


def extract_diverse_reference_ligands(
    symbol: str,
    act_rows: list[dict[str, Any]],
    forbidden_smiles: set[str],
) -> list[dict[str, Any]]:
    candidates: list[tuple[int, float, dict[str, Any], Any]] = []
    seen: set[str] = set()
    for rec in act_rows:
        smi = rec.get("canonical_smiles")
        if not smi:
            continue
        try:
            pchembl = float(rec.get("pchembl_value"))
        except (TypeError, ValueError):
            continue
        if pchembl < 6.0:
            continue
        mol_id = str(rec.get("molecule_chembl_id", "")).strip()
        pref = rec.get("molecule_pref_name")
        label = str(pref).strip() if pref else mol_id
        try:
            std = standardize_smiles(smi, name=label)
        except InvalidSmilesError:
            continue
        if not std.applicability_domain.get("in_domain", False):
            continue
        flat = Chem.MolToSmiles(std.mol, isomericSmiles=False, canonical=True)
        if std.canonical_smiles in forbidden_smiles or flat in forbidden_smiles:
            continue
        if std.canonical_smiles in seen:
            continue
        seen.add(std.canonical_smiles)
        try:
            val_nm = round(10.0 ** (9.0 - pchembl), 2)
        except OverflowError:
            val_nm = 0.0
        entry = {
            "name": label,
            "smiles": std.canonical_smiles,
            "action": "inhibitor",
            "data_status": "chembl_curated",
            "molecule_chembl_id": mol_id,
            "assay_chembl_id": str(rec.get("assay_chembl_id", "")),
            "standard_type": str(rec.get("standard_type", "IC50")),
            "normalized_value_nM": val_nm,
            "pchembl_value": round(pchembl, 2),
            "source_note": (
                f"ChEMBL curated {symbol} inhibitor ({mol_id}, "
                f"{rec.get('standard_type', 'IC50')}={val_nm} nM, pChEMBL={pchembl:.2f})"
            ),
        }
        candidates.append((1 if pref else 0, pchembl, entry, std.fingerprint))

    candidates.sort(key=lambda x: (-x[0], -x[1], x[2]["name"]))
    selected: list[dict[str, Any]] = []
    selected_fps: list[Any] = []
    for _, _, entry, fp in candidates:
        if any(tanimoto_similarity(fp, sfp) >= DIVERSITY_TANIMOTO_CUTOFF for sfp in selected_fps):
            continue
        selected.append(entry)
        selected_fps.append(fp)
        if len(selected) >= MAX_CHEMBL_INHIBITORS_PER_ENZYME:
            break
    return selected


def build_organ_weights(
    symbol: str,
    gtex_records: list[dict[str, Any]],
) -> tuple[dict[str, float], dict[str, float], str]:
    rna_norm, max_tpm = _extract_gtex_organs(gtex_records)
    # Use GTEx directly when at least one mapped organ reaches >= 1.0 TPM.
    if rna_norm:
        filtered = {oid: val for oid, val in rna_norm.items() if val >= HYBRID_MIN_WEIGHT}
        if not filtered:
            filtered = rna_norm
        peak = max(filtered.values()) or 1.0
        organs = {oid: round(val / peak, 2) for oid, val in sorted(filtered.items())}
        status = "gtex_v8_rna_curated"
        # For neuronal receptors whose bulk-brain TPM is <1.0 (localized nuclei like substantia nigra / brainstem),
        # ensure primary clinically established target organs are represented if missed by bulk TPM.
        if symbol in NEURONAL_LOW_TPM_FALLBACK:
            for oid, floor_w in NEURONAL_LOW_TPM_FALLBACK[symbol].items():
                if oid not in organs:
                    organs[oid] = floor_w
                    status = "gtex_v8_rna_with_anatomical_nucleus_floor"
        return organs, max_tpm, status

    # If all tissues are < 1.0 TPM in bulk GTEx, normalize log1p over non-zero tissues + fallback.
    nonzero = {oid: tpm for oid, tpm in max_tpm.items() if tpm > 0.05}
    if nonzero:
        gmax = max(nonzero.values())
        denom = math.log1p(gmax) or 1.0
        organs = {oid: round(math.log1p(tpm) / denom, 2) for oid, tpm in sorted(nonzero.items())}
        if symbol in NEURONAL_LOW_TPM_FALLBACK:
            for oid, w in NEURONAL_LOW_TPM_FALLBACK[symbol].items():
                organs[oid] = max(organs.get(oid, 0.0), w)
        return organs, max_tpm, "gtex_v8_low_tpm_with_anatomical_floor"

    fallback = NEURONAL_LOW_TPM_FALLBACK.get(symbol, {"organ-brain": 1.0})
    return dict(fallback), max_tpm, "bowes_anatomical_literature_fallback"


def main() -> None:
    forbidden = collect_forbidden_smiles()
    print(f"Collected {len(forbidden)} forbidden benchmark/combo SMILES (zero-leakage).", flush=True)

    with ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(fetch_target_assets, BOWES_TARGETS))

    subgraph = json.loads(SUBGRAPH_PATH.read_text(encoding="utf-8"))
    bowes_symbols = {s["symbol"] for s in BOWES_TARGETS}
    # Preserve the 15 original core targets untouched (remove any prior Bowes entries for idempotency).
    base_enzymes = [e for e in subgraph["enzymes"] if e["symbol"] not in bowes_symbols]

    new_entries: list[dict[str, Any]] = []
    for item in results:
        spec = item["spec"]
        sym = spec["symbol"]
        hpa = item["hpa"]
        gtex = item["gtex"]
        organs, max_tpm, organ_status = build_organ_weights(sym, gtex["data"])
        ref_ligands = extract_diverse_reference_ligands(sym, item["act_rows"], forbidden)

        entry = {
            "uniprot_id": spec["uniprot_id"],
            "symbol": sym,
            "name": spec["name"],
            "role": spec["role"],
            "panel_tier": "bowes_safety_pharmacology",
            "hazard_class": spec["hazard_class"],
            "data_status": "chembl_gtex_bowes_curated",
            "organs": organs,
            "reference_ligands": ref_ligands,
            "organs_data_status": organ_status,
            "ensembl_id": spec["ensembl_id"],
            "target_chembl_id": spec["target_chembl_id"],
            "hpa_metadata": {
                "gene_symbol": hpa.get("Gene", sym),
                "rna_tissue_specificity": hpa.get("RNA tissue specificity"),
                "rna_tissue_distribution": hpa.get("RNA tissue distribution"),
                "tissue_expression_cluster": hpa.get("Tissue expression cluster"),
            },
            "gtex_metadata": {
                "gencode_id": gtex["gencode_id"],
                "max_tpm_by_organ": max_tpm,
            },
        }
        new_entries.append(entry)
        print(
            f"  {sym:9s} | {spec['target_chembl_id']:11s} | act={len(item['act_rows']):4d} "
            f"in10={len(item['inact10_rows']):4d} in30={len(item['inact30_rows']):4d} "
            f"refs={len(ref_ligands):2d} | {organs}",
            flush=True,
        )

    subgraph["enzymes"] = base_enzymes + new_entries
    subgraph["_metadata"]["schema_version"] = "0.4.0"
    subgraph["_metadata"]["curation_date"] = CURATION_DATE
    subgraph["_metadata"]["panel_summary"] = (
        f"{len(subgraph['enzymes'])} human targets "
        f"({len(base_enzymes)} core ADME/Tox + {len(new_entries)} Bowes et al. 2012 safety pharmacology targets)"
    )
    SUBGRAPH_PATH.write_text(json.dumps(subgraph, indent=2) + "\n", encoding="utf-8")
    print(f"\nUpdated {SUBGRAPH_PATH} -> {len(subgraph['enzymes'])} total targets.", flush=True)


if __name__ == "__main__":
    main()
