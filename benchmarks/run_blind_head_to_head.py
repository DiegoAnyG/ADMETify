#!/usr/bin/env python3
"""Pre-registered double-blind head-to-head benchmark: ADMETify vs ADMET-AI (+ optional portals).

Constructs and freezes a double-blind cohort strictly unseen by BOTH:
  1. ADMETify (max_train_tanimoto < 0.999 vs QsarModelRegistry train_fps), and
  2. ADMET-AI / TDC public training sets (absent by canonical SMILES AND InChIKey[:14]).

Protocol: benchmarks/blind_benchmark_protocol.md (all thresholds pre-specified a priori).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    matthews_corrcoef,
    recall_score,
    roc_auc_score,
)

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.chemistry import InvalidSmilesError, standardize_smiles  # noqa: E402
from core.qsar import (  # noqa: E402
    QsarModelRegistry,
    bootstrap_binary_metrics_ci,
    expected_calibration_error,
    murcko_scaffold_smiles,
)

DEFAULT_COHORT_PATH = ROOT / "benchmarks" / "blind_head_to_head_cohort.json"
DEFAULT_PORTAL_INPUTS_DIR = ROOT / "benchmarks" / "blind_portal_inputs"
DEFAULT_RESULTS_JSON = ROOT / "benchmarks" / "results" / "blind_head_to_head_report.json"
DEFAULT_FIG_PNG = ROOT / "benchmarks" / "results" / "blind_head_to_head_comparison.png"
DEFAULT_FIG_SVG = ROOT / "benchmarks" / "results" / "blind_head_to_head_comparison.svg"
DEFAULT_ADMET_AI_PYTHON = "/home/diego/adme/.venv/bin/python"

MAX_PER_CLASS = 200
PORTAL_PER_CLASS = 5
SEED = 42
N_BOOTSTRAP = 1000
ADMET_AI_THRESHOLD = 0.50

TARGET_SPECS: tuple[dict[str, str], ...] = (
    {
        "target": "CYP1A2",
        "admet_ai_col": "CYP1A2_Veith",
        "tdc_file": "/tmp/admetify_phase3_harmonized/cyp1a2_veith.tab",
        "chembl_act": "/tmp/admetify_pic50_v2/CYP1A2_act_3k.json",
        "chembl_inact": "/tmp/admetify_pic50_v2/CYP1A2_inact_1k.json",
        "swissadme_col": "CYP1A2 inhibitor",
        "admetlab3_col": "CYP1A2-inh",
    },
    {
        "target": "CYP2C19",
        "admet_ai_col": "CYP2C19_Veith",
        "tdc_file": "/tmp/admetify_phase3_harmonized/cyp2c19_veith.tab",
        "chembl_act": "/tmp/admetify_pic50_v2/CYP2C19_act_3k.json",
        "chembl_inact": "/tmp/admetify_pic50_v2/CYP2C19_inact_1k.json",
        "swissadme_col": "CYP2C19 inhibitor",
        "admetlab3_col": "CYP2C19-inh",
    },
    {
        "target": "CYP2C9",
        "admet_ai_col": "CYP2C9_Veith",
        "tdc_file": "/tmp/admetify_phase3_harmonized/cyp2c9_veith.tab",
        "chembl_act": "/tmp/admetify_pic50_v2/CYP2C9_act_3k.json",
        "chembl_inact": "/tmp/admetify_pic50_v2/CYP2C9_inact_1k.json",
        "swissadme_col": "CYP2C9 inhibitor",
        "admetlab3_col": "CYP2C9-inh",
    },
    {
        "target": "CYP2D6",
        "admet_ai_col": "CYP2D6_Veith",
        "tdc_file": "/tmp/admetify_phase3_harmonized/cyp2d6_veith.tab",
        "chembl_act": "/tmp/admetify_pic50_v2/CYP2D6_act_3k.json",
        "chembl_inact": "/tmp/admetify_pic50_v2/CYP2D6_inact_1k.json",
        "swissadme_col": "CYP2D6 inhibitor",
        "admetlab3_col": "CYP2D6-inh",
    },
    {
        "target": "CYP3A4",
        "admet_ai_col": "CYP3A4_Veith",
        "tdc_file": "/tmp/admetify_phase3_harmonized/cyp3a4_veith.tab",
        "chembl_act": "/tmp/admetify_pic50_v2/CYP3A4_act_3k.json",
        "chembl_inact": "/tmp/admetify_pic50_v2/CYP3A4_inact_1k.json",
        "swissadme_col": "CYP3A4 inhibitor",
        "admetlab3_col": "CYP3A4-inh",
    },
    {
        "target": "hERG",
        "admet_ai_col": "hERG",
        "tdc_file": "/tmp/admetify_external_benchmarks/tdc_herg.tab",
        "chembl_act": "/tmp/admetify_pic50_v2/hERG_act_3k.json",
        "chembl_inact": "/tmp/admetify_pic50_v2/hERG_inact_1k.json",
        "swissadme_col": "",
        "admetlab3_col": "hERG",
    },
)


def _inchikey14(mol: Chem.Mol) -> str:
    try:
        ik = Chem.MolToInchiKey(mol)
        return ik[:14] if ik else ""
    except Exception:
        return ""


def _load_tdc_exclusions(path: str) -> tuple[set[str], set[str]]:
    df = pd.read_csv(path, sep="\t")
    smiles_set: set[str] = set()
    ik14_set: set[str] = set()
    for raw in df["Drug"].dropna():
        raw_s = str(raw).strip()
        try:
            std = standardize_smiles(raw_s)
            smiles_set.add(std.canonical_smiles)
            ik = _inchikey14(std.mol)
            if ik:
                ik14_set.add(ik)
        except InvalidSmilesError:
            pass
        m = Chem.MolFromSmiles(raw_s)
        if m is not None:
            smiles_set.add(Chem.MolToSmiles(m, canonical=True))
            ik = _inchikey14(m)
            if ik:
                ik14_set.add(ik)
    return smiles_set, ik14_set


def _sample_diverse_newest(records: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    ordered = sorted(
        records,
        key=lambda r: (-int(r["min_document_year"]), str(r["canonical_smiles"])),
    )
    seen_scaffolds: set[str] = set()
    chosen: list[dict[str, Any]] = []
    overflow: list[dict[str, Any]] = []
    for rec in ordered:
        scaf = rec["murcko_scaffold"]
        if scaf not in seen_scaffolds:
            seen_scaffolds.add(scaf)
            chosen.append(rec)
            if len(chosen) >= k:
                return chosen
        else:
            overflow.append(rec)
    for rec in overflow:
        chosen.append(rec)
        if len(chosen) >= k:
            break
    return chosen


def build_frozen_cohort(registry: QsarModelRegistry, out_path: Path) -> dict[str, Any]:
    targets_payload: dict[str, Any] = {}
    for spec in TARGET_SPECS:
        target = spec["target"]
        tdc_smis, tdc_ik14 = _load_tdc_exclusions(spec["tdc_file"])
        train_fps = registry._get_decoded_train_fps(target)

        by_smi: dict[str, dict[str, Any]] = {}
        for path_key, forced_label in (("chembl_act", 1), ("chembl_inact", 0)):
            p = Path(spec[path_key])
            if not p.exists():
                raise FileNotFoundError(f"Missing ChEMBL cache file: {p}")
            rows = json.loads(p.read_text(encoding="utf-8"))
            for r in rows:
                raw_s = r.get("canonical_smiles") or r.get("smiles")
                if not raw_s:
                    continue
                try:
                    std = standardize_smiles(str(raw_s))
                except InvalidSmilesError:
                    continue
                if not std.applicability_domain.get("in_domain", False):
                    continue
                cs = std.canonical_smiles
                ik14 = _inchikey14(std.mol)
                if cs in tdc_smis or (ik14 and ik14 in tdc_ik14):
                    continue
                yr_raw = r.get("document_year")
                yr = int(yr_raw) if yr_raw is not None else 0
                if cs not in by_smi:
                    by_smi[cs] = {
                        "canonical_smiles": cs,
                        "inchikey14": ik14,
                        "murcko_scaffold": murcko_scaffold_smiles(std),
                        "label": forced_label,
                        "min_document_year": yr,
                        "max_document_year": yr,
                        "fp": std.fingerprint,
                    }
                else:
                    if by_smi[cs]["label"] != forced_label:
                        by_smi[cs]["label"] = -1
                    if yr > 0:
                        if by_smi[cs]["min_document_year"] == 0 or yr < by_smi[cs]["min_document_year"]:
                            by_smi[cs]["min_document_year"] = yr
                        by_smi[cs]["max_document_year"] = max(by_smi[cs]["max_document_year"], yr)

        eligible_pos: list[dict[str, Any]] = []
        eligible_neg: list[dict[str, Any]] = []
        seen_ik14: set[str] = set()
        # Sort before deduplicating by InChIKey14 so ties are deterministic
        for cs in sorted(by_smi.keys()):
            rec = by_smi[cs]
            if rec["label"] not in (0, 1):
                continue
            ik = rec["inchikey14"]
            if ik and ik in seen_ik14:
                continue
            max_sim = float(max(DataStructs.BulkTanimotoSimilarity(rec["fp"], train_fps))) if train_fps else 0.0
            if max_sim >= 0.999:
                continue
            if ik:
                seen_ik14.add(ik)
            clean_rec = {
                "canonical_smiles": rec["canonical_smiles"],
                "inchikey14": ik,
                "murcko_scaffold": rec["murcko_scaffold"],
                "label": int(rec["label"]),
                "min_document_year": int(rec["min_document_year"]),
                "admetify_max_tanimoto": round(max_sim, 4),
            }
            if rec["label"] == 1:
                eligible_pos.append(clean_rec)
            else:
                eligible_neg.append(clean_rec)

        sel_pos = _sample_diverse_newest(eligible_pos, MAX_PER_CLASS)
        sel_neg = _sample_diverse_newest(eligible_neg, MAX_PER_CLASS)
        combined = sel_pos + sel_neg
        for idx, rec in enumerate(combined, start=1):
            rec["compound_id"] = f"{target}_{'POS' if rec['label'] == 1 else 'NEG'}_{idx:03d}"

        years = [r["min_document_year"] for r in combined if r["min_document_year"] > 0]
        targets_payload[target] = {
            "admet_ai_col": spec["admet_ai_col"],
            "tdc_excluded_count": len(tdc_smis),
            "eligible_pos_count": len(eligible_pos),
            "eligible_neg_count": len(eligible_neg),
            "selected_pos_count": len(sel_pos),
            "selected_neg_count": len(sel_neg),
            "n_selected": len(combined),
            "n_unique_scaffolds": len({r["murcko_scaffold"] for r in combined}),
            "min_year": min(years) if years else None,
            "max_year": max(years) if years else None,
            "n_post_2020": sum(1 for r in combined if r["min_document_year"] >= 2020),
            "records": combined,
        }
        print(
            f"[cohort] {target:8s}: eligible P={len(eligible_pos):4d}/N={len(eligible_neg):4d} -> "
            f"selected P={len(sel_pos):3d}/N={len(sel_neg):3d} "
            f"(scaf={targets_payload[target]['n_unique_scaffolds']:3d}, >=2020={targets_payload[target]['n_post_2020']:3d})"
        )

    payload = {
        "protocol_file": "benchmarks/blind_benchmark_protocol.md",
        "seed": SEED,
        "max_per_class": MAX_PER_CLASS,
        "excluded_targets": {
            "P-gp": "Only 10 double-blind negatives in local ChEMBL cache (insufficient for reliable balanced CIs)."
        },
        "targets": targets_payload,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote frozen cohort -> {out_path}")
    return payload


def export_portal_inputs(cohort: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for target, tdata in cohort["targets"].items():
        pos = [r for r in tdata["records"] if r["label"] == 1]
        neg = [r for r in tdata["records"] if r["label"] == 0]
        pos_sel = sorted(pos, key=lambda r: (-r["min_document_year"], r["compound_id"]))[:PORTAL_PER_CLASS]
        neg_sel = sorted(neg, key=lambda r: (-r["min_document_year"], r["compound_id"]))[:PORTAL_PER_CLASS]
        for r in pos_sel + neg_sel:
            rows.append(
                {
                    "compound_id": r["compound_id"],
                    "target": target,
                    "smiles": r["canonical_smiles"],
                    "label": r["label"],
                    "min_document_year": r["min_document_year"],
                    "admetify_max_tanimoto": r["admetify_max_tanimoto"],
                }
            )

    (out_dir / "blind_portal_60_swissadme.txt").write_text(
        "\n".join(f"{r['smiles']} {r['compound_id']}" for r in rows) + "\n",
        encoding="utf-8",
    )
    (out_dir / "blind_portal_60_admetlab3.smi").write_text(
        "\n".join(f"{r['smiles']}\t{r['compound_id']}" for r in rows) + "\n",
        encoding="utf-8",
    )
    with (out_dir / "blind_portal_60_protox3.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["compound_id", "target", "smiles"])
        w.writeheader()
        for r in rows:
            w.writerow({"compound_id": r["compound_id"], "target": r["target"], "smiles": r["smiles"]})

    manifest = {
        "n_compounds": len(rows),
        "per_target": {t: sum(1 for r in rows if r["target"] == t) for t in cohort["targets"]},
        "records": rows,
    }
    (out_dir / "blind_portal_60_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    readme = """# Blind 60-Compound Web-Portal Batch Inputs

Stratified prospective subset (`5` active + `5` inactive per target, newest `document_year` first) frozen from `benchmarks/blind_head_to_head_cohort.json`.

- **SwissADME** (`http://www.swissadme.ch`): paste `blind_portal_60_swissadme.txt`, export CSV as `benchmarks/blind_portal_exports/swissadme_blind.csv`.
- **ADMETlab 3.0** (`https://admetlab3.scbdd.com/server/screening`): upload `blind_portal_60_admetlab3.smi`, export CSV as `benchmarks/blind_portal_exports/admetlab3_blind.csv`.
- **ProTox-3.0** (`https://tox.charite.de/protox3/`): submit rows from `blind_portal_60_protox3.csv`, save JSON list as `benchmarks/blind_portal_exports/protox3_blind.json`.

Re-run scoring with:

```bash
python3 benchmarks/run_blind_head_to_head.py --portal-dir benchmarks/blind_portal_exports
```
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    print(f"Exported {len(rows)} web-portal batch inputs -> {out_dir}")
    return manifest


def run_batched_admet_ai(python_bin: str, smiles_list: list[str], cols: list[str]) -> dict[str, dict[str, float | None]]:
    marker = "__ADMETIFY_BLIND_ADMET_AI__:"
    payload = {"smiles": smiles_list, "cols": cols}
    script = (
        "import contextlib, json, math, sys\n"
        "data = json.loads(sys.stdin.read())\n"
        "smis = data['smiles']\n"
        "cols = data['cols']\n"
        "out = {}\n"
        "with contextlib.redirect_stdout(sys.stderr):\n"
        "    from admet_ai import ADMETModel\n"
        "    m = ADMETModel()\n"
        "    df = m.predict(smiles=smis)\n"
        "    for i, smi in enumerate(smis):\n"
        "        row_data = df.iloc[i]\n"
        "        vals = {}\n"
        "        for c in cols:\n"
        "            v = float(row_data[c])\n"
        "            vals[c] = None if not math.isfinite(v) else round(v, 6)\n"
        "        out[smi] = vals\n"
        f"print({marker!r} + json.dumps(out))\n"
    )
    print(f"[admet-ai] Running single batched prediction for {len(smiles_list)} unique SMILES...")
    proc = subprocess.run(
        [python_bin, "-c", script],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        timeout=900,
        check=True,
    )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(marker):
            return dict(json.loads(line[len(marker) :]))
    raise RuntimeError(f"Missing output marker from admet-ai worker. stderr tail:\n{proc.stderr[-800:]}")


def _compute_metrics(y: np.ndarray, probs: np.ndarray, thr: float) -> dict[str, Any]:
    y_arr = np.asarray(y, dtype=np.int32)
    p_arr = np.asarray(probs, dtype=np.float64)
    preds = (p_arr >= float(thr)).astype(np.int32)
    n_pos = int(np.sum(y_arr == 1))
    n_neg = int(np.sum(y_arr == 0))
    if n_pos == 0 or n_neg == 0:
        return {
            "n": int(len(y_arr)),
            "n_pos": n_pos,
            "n_neg": n_neg,
            "threshold": round(float(thr), 4),
            "status": "single_class",
        }
    roc = float(roc_auc_score(y_arr, p_arr))
    pr = float(average_precision_score(y_arr, p_arr))
    mcc = float(matthews_corrcoef(y_arr, preds)) if len(np.unique(preds)) > 1 else 0.0
    sens = float(recall_score(y_arr, preds, pos_label=1, zero_division=0))
    spec = float(recall_score(y_arr, preds, pos_label=0, zero_division=0))
    brier = float(brier_score_loss(y_arr, p_arr))
    ece = expected_calibration_error(y_arr, p_arr)
    cis = bootstrap_binary_metrics_ci(
        y_arr, p_arr, thr, preds=preds, n_bootstrap=N_BOOTSTRAP, seed=SEED, include_calibration=True
    )
    return {
        "n": int(len(y_arr)),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "threshold": round(float(thr), 4),
        "roc_auc": round(roc, 4),
        "pr_auc": round(pr, 4),
        "mcc": round(mcc, 4),
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "brier_score": round(brier, 4),
        "ece": round(ece, 4),
        **cis,
    }


def _paired_bootstrap_delta(
    y: np.ndarray,
    p_adm: np.ndarray,
    thr_adm: float,
    p_ai: np.ndarray,
    thr_ai: float,
) -> dict[str, Any]:
    y_arr = np.asarray(y, dtype=np.int32)
    pa = np.asarray(p_adm, dtype=np.float64)
    pb = np.asarray(p_ai, dtype=np.float64)
    pos_idx = np.where(y_arr == 1)[0]
    neg_idx = np.where(y_arr == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return {"status": "single_class"}

    pred_a = (pa >= thr_adm).astype(np.int32)
    pred_b = (pb >= thr_ai).astype(np.int32)
    obs_d_auc = float(roc_auc_score(y_arr, pa) - roc_auc_score(y_arr, pb))
    mcc_a = float(matthews_corrcoef(y_arr, pred_a)) if len(np.unique(pred_a)) > 1 else 0.0
    mcc_b = float(matthews_corrcoef(y_arr, pred_b)) if len(np.unique(pred_b)) > 1 else 0.0
    obs_d_mcc = mcc_a - mcc_b

    rng = np.random.default_rng(SEED)
    d_aucs: list[float] = []
    d_mccs: list[float] = []
    for _ in range(N_BOOTSTRAP):
        b_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        b_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        b_idx = np.concatenate([b_pos, b_neg])
        yb = y_arr[b_idx]
        d_aucs.append(float(roc_auc_score(yb, pa[b_idx]) - roc_auc_score(yb, pb[b_idx])))
        ma = float(matthews_corrcoef(yb, pred_a[b_idx])) if len(np.unique(pred_a[b_idx])) > 1 else 0.0
        mb = float(matthews_corrcoef(yb, pred_b[b_idx])) if len(np.unique(pred_b[b_idx])) > 1 else 0.0
        d_mccs.append(ma - mb)

    da = np.asarray(d_aucs)
    dm = np.asarray(d_mccs)
    p_auc = float(2.0 * min(np.mean(da <= 0.0), np.mean(da >= 0.0)))
    p_mcc = float(2.0 * min(np.mean(dm <= 0.0), np.mean(dm >= 0.0)))
    return {
        "delta_roc_auc": round(obs_d_auc, 4),
        "delta_roc_auc_ci95": [round(float(np.percentile(da, 2.5)), 4), round(float(np.percentile(da, 97.5)), 4)],
        "delta_roc_auc_p_value": round(min(1.0, p_auc), 4),
        "delta_mcc": round(obs_d_mcc, 4),
        "delta_mcc_ci95": [round(float(np.percentile(dm, 2.5)), 4), round(float(np.percentile(dm, 97.5)), 4)],
        "delta_mcc_p_value": round(min(1.0, p_mcc), 4),
    }


def _canon_smi(raw: Any) -> str | None:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s.lower() == "nan":
        return None
    m = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m, canonical=True) if m is not None else s


def _binary_summary_with_acc(y: np.ndarray, probs: np.ndarray, thr: float) -> dict[str, Any]:
    m = _compute_metrics(y, probs, thr)
    if m.get("status") == "single_class":
        return m
    preds = (np.asarray(probs, dtype=np.float64) >= float(thr)).astype(np.int32)
    y_arr = np.asarray(y, dtype=np.int32)
    tp = int(np.sum((preds == 1) & (y_arr == 1)))
    fp = int(np.sum((preds == 1) & (y_arr == 0)))
    fn = int(np.sum((preds == 0) & (y_arr == 1)))
    m["accuracy"] = round(float(np.mean(preds == y_arr)), 4)
    m["f1"] = round(float(2 * tp / max(2 * tp + fp + fn, 1)), 4)
    return m


def _ingest_portal_exports(
    portal_dir: Path | None,
    cohort: dict[str, Any],
    *,
    adm_scores: dict[tuple[str, str], float] | None = None,
    adm_thresholds: dict[str, float] | None = None,
    ai_scores: dict[tuple[str, str], float] | None = None,
) -> dict[str, Any]:
    if portal_dir is None or not portal_dir.exists():
        return {
            "status": "pending_online_upload",
            "note": "Batch inputs exported to benchmarks/blind_portal_inputs/ for SwissADME, ADMETlab 3.0, and ProTox-3.0.",
        }
    manifest_p = DEFAULT_PORTAL_INPUTS_DIR / "blind_portal_60_manifest.json"
    manifest_recs = json.loads(manifest_p.read_text(encoding="utf-8"))["records"] if manifest_p.exists() else []
    portal_ids = {(r["target"], r["compound_id"]) for r in manifest_recs}

    out: dict[str, Any] = {"status": "checked", "portals": {}, "matched_portal_60": {}}
    swiss_by_id: dict[str, Any] = {}
    swiss_p = portal_dir / "swissadme_blind.csv"
    if swiss_p.exists():
        sdf = pd.read_csv(swiss_p)
        swiss_by_id = {str(r.get("Molecule", "")).strip(): r for _, r in sdf.iterrows()}
        res_s: dict[str, Any] = {}
        for spec in TARGET_SPECS:
            col = spec["swissadme_col"]
            if not col or col not in sdf.columns:
                continue
            ys, ps = [], []
            for rec in cohort["targets"][spec["target"]]["records"]:
                row = swiss_by_id.get(rec["compound_id"])
                if row is None:
                    continue
                val = str(row[col]).strip().lower()
                if val in ("yes", "no"):
                    ys.append(rec["label"])
                    ps.append(1.0 if val == "yes" else 0.0)
            if len(ys) >= 4 and len(set(ys)) == 2:
                res_s[spec["target"]] = _binary_summary_with_acc(np.array(ys), np.array(ps), 0.50)
        out["portals"]["swissadme"] = {"n_rows": len(sdf), "per_target": res_s}

    al_by_smi: dict[str, Any] = {}
    al_df: pd.DataFrame | None = None
    al_p = portal_dir / "admetlab3_blind.csv"
    if al_p.exists():
        al_df = pd.read_csv(al_p, encoding="utf-8-sig")
        smi_col = "raw_smiles" if "raw_smiles" in al_df.columns else ("smiles" if "smiles" in al_df.columns else ("SMILES" if "SMILES" in al_df.columns else None))
        if smi_col:
            for _, r in al_df.iterrows():
                for candidate_col in (smi_col, "smiles", "SMILES"):
                    if candidate_col in al_df.columns:
                        cs = _canon_smi(r.get(candidate_col))
                        if cs:
                            al_by_smi[cs] = r
        res_a: dict[str, Any] = {}
        for spec in TARGET_SPECS:
            col = spec["admetlab3_col"]
            if not col or col not in al_df.columns:
                continue
            ys, ps = [], []
            for rec in cohort["targets"][spec["target"]]["records"]:
                if portal_ids and (spec["target"], rec["compound_id"]) not in portal_ids:
                    continue
                row = al_by_smi.get(_canon_smi(rec["canonical_smiles"]))
                if row is None:
                    continue
                try:
                    v = float(row[col])
                except Exception:
                    continue
                if math.isfinite(v):
                    ys.append(rec["label"])
                    ps.append(v)
            if len(ys) >= 4 and len(set(ys)) == 2:
                res_a[spec["target"]] = _binary_summary_with_acc(np.array(ys), np.array(ps), 0.50)
        out["portals"]["admetlab3"] = {"n_rows": len(al_df), "per_target": res_a}

    # Build matched pooled comparisons on exact same molecules
    if manifest_recs and adm_scores is not None and ai_scores is not None and adm_thresholds is not None:
        # 5-CYP matched panel (includes SwissADME + ADMETlab 3.0 + ADMET-AI + ADMETify)
        cyp_specs = [s for s in TARGET_SPECS if s["swissadme_col"]]
        y_5, adm_5, adm_5_pred, ai_5, al_5, sw_5 = [], [], [], [], [], []
        y_6, adm_6, adm_6_pred, ai_6, al_6 = [], [], [], [], []
        by_t_cid = {
            (t, r["compound_id"]): r for t, td in cohort["targets"].items() for r in td["records"]
        }
        for spec in TARGET_SPECS:
            t = spec["target"]
            for mrec in manifest_recs:
                if mrec["target"] != t:
                    continue
                cid = mrec["compound_id"]
                rec = by_t_cid.get((t, cid))
                if rec is None:
                    continue
                a_val = adm_scores.get((t, cid))
                i_val = ai_scores.get((t, cid))
                cs = _canon_smi(rec["canonical_smiles"])
                al_row = al_by_smi.get(cs) if al_df is not None else None
                al_val = None
                if al_row is not None and spec["admetlab3_col"] in al_df.columns:
                    try:
                        vv = float(al_row[spec["admetlab3_col"]])
                        al_val = vv if math.isfinite(vv) else None
                    except Exception:
                        al_val = None
                if a_val is not None and i_val is not None and al_val is not None:
                    y_6.append(int(rec["label"]))
                    adm_6.append(float(a_val))
                    adm_6_pred.append(1.0 if float(a_val) >= float(adm_thresholds.get(t, 0.50)) else 0.0)
                    ai_6.append(float(i_val))
                    al_6.append(float(al_val))
                sw_row = swiss_by_id.get(cid) if swiss_by_id else None
                sw_val = None
                if sw_row is not None and spec["swissadme_col"]:
                    raw_sw = str(sw_row.get(spec["swissadme_col"], "")).strip().lower()
                    if raw_sw in ("yes", "no"):
                        sw_val = 1.0 if raw_sw == "yes" else 0.0
                if spec in cyp_specs and a_val is not None and i_val is not None and al_val is not None and sw_val is not None:
                    y_5.append(int(rec["label"]))
                    adm_5.append(float(a_val))
                    adm_5_pred.append(1.0 if float(a_val) >= float(adm_thresholds.get(t, 0.50)) else 0.0)
                    ai_5.append(float(i_val))
                    al_5.append(float(al_val))
                    sw_5.append(float(sw_val))

        if len(y_5) >= 10 and len(set(y_5)) == 2:
            y5a = np.array(y_5, dtype=np.int32)
            out["matched_portal_60"]["cyp5_matched_4platform"] = {
                "n_pairs": len(y_5),
                "admetify": {**_binary_summary_with_acc(y5a, np.array(adm_5_pred), 0.50), "roc_auc": _compute_metrics(y5a, np.array(adm_5), 0.50)["roc_auc"], "roc_auc_ci95": _compute_metrics(y5a, np.array(adm_5), 0.50)["roc_auc_ci95"], "brier_score": _compute_metrics(y5a, np.array(adm_5), 0.50)["brier_score"], "ece": _compute_metrics(y5a, np.array(adm_5), 0.50)["ece"]},
                "admet_ai": _binary_summary_with_acc(y5a, np.array(ai_5), 0.50),
                "admetlab3": _binary_summary_with_acc(y5a, np.array(al_5), 0.50),
                "swissadme": _binary_summary_with_acc(y5a, np.array(sw_5), 0.50),
            }
        if len(y_6) >= 10 and len(set(y_6)) == 2:
            y6a = np.array(y_6, dtype=np.int32)
            out["matched_portal_60"]["all6_matched_3platform"] = {
                "n_pairs": len(y_6),
                "admetify": {**_binary_summary_with_acc(y6a, np.array(adm_6_pred), 0.50), "roc_auc": _compute_metrics(y6a, np.array(adm_6), 0.50)["roc_auc"], "roc_auc_ci95": _compute_metrics(y6a, np.array(adm_6), 0.50)["roc_auc_ci95"], "brier_score": _compute_metrics(y6a, np.array(adm_6), 0.50)["brier_score"], "ece": _compute_metrics(y6a, np.array(adm_6), 0.50)["ece"]},
                "admet_ai": _binary_summary_with_acc(y6a, np.array(ai_6), 0.50),
                "admetlab3": _binary_summary_with_acc(y6a, np.array(al_6), 0.50),
            }

    if not out["portals"]:
        out["status"] = "pending_online_upload"
        out["note"] = f"No swissadme_blind.csv or admetlab3_blind.csv found in {portal_dir}."
    else:
        out["status"] = "executed_live"
    return out


def _plot_comparison(report: dict[str, Any], png_path: Path, svg_path: Path) -> None:
    targets = list(report["targets"].keys())
    labels = targets + ["Macro Mean"]

    adm_auc = [report["targets"][t]["admetify"]["roc_auc"] for t in targets]
    adm_lo = [report["targets"][t]["admetify"]["roc_auc_ci95"][0] for t in targets]
    adm_hi = [report["targets"][t]["admetify"]["roc_auc_ci95"][1] for t in targets]

    ai_auc = [report["targets"][t]["admet_ai"]["roc_auc"] for t in targets]
    ai_lo = [report["targets"][t]["admet_ai"]["roc_auc_ci95"][0] for t in targets]
    ai_hi = [report["targets"][t]["admet_ai"]["roc_auc_ci95"][1] for t in targets]

    adm_mean = float(np.mean(adm_auc))
    ai_mean = float(np.mean(ai_auc))
    adm_auc.append(adm_mean)
    ai_auc.append(ai_mean)
    adm_err_lo = [max(0.0, a - l) for a, l in zip(adm_auc[:-1], adm_lo)] + [0.0]
    adm_err_hi = [max(0.0, h - a) for a, h in zip(adm_auc[:-1], adm_hi)] + [0.0]
    ai_err_lo = [max(0.0, a - l) for a, l in zip(ai_auc[:-1], ai_lo)] + [0.0]
    ai_err_hi = [max(0.0, h - a) for a, h in zip(ai_auc[:-1], ai_hi)] + [0.0]

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), gridspec_kw={"width_ratios": [1.35, 1.0, 1.15]})

    # Panel A: Grouped ROC-AUC with 95% bootstrap CI
    ax = axes[0]
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, adm_auc, width=w, color="#0f766e", label="ADMETify (v2.2.0)", zorder=3)
    ax.errorbar(x - w / 2, adm_auc, yerr=[adm_err_lo, adm_err_hi], fmt="none", ecolor="#0f172a", elinewidth=1.0, capsize=2.5, zorder=4)
    ax.bar(x + w / 2, ai_auc, width=w, color="#475569", label="ADMET-AI (Chemprop)", zorder=3)
    ax.errorbar(x + w / 2, ai_auc, yerr=[ai_err_lo, ai_err_hi], fmt="none", ecolor="#0f172a", elinewidth=1.0, capsize=2.5, zorder=4)
    ax.axvline(len(targets) - 0.5, color="#cbd5e1", linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=9)
    ax.set_ylim(0.45, 1.04)
    ax.set_ylabel("ROC-AUC (95% bootstrap CI)")
    ax.set_title("A. Double-Blind Discrimination (Unseen by Both)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", color="#e2e8f0", linewidth=0.7, zorder=0)
    ax.legend(frameon=False, fontsize=8.3, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)

    # Panel B: Paired Delta ROC-AUC forest plot
    ax = axes[1]
    y_pos = np.arange(len(targets))[::-1]
    deltas = [report["targets"][t]["paired_delta"]["delta_roc_auc"] for t in targets]
    d_lo = [report["targets"][t]["paired_delta"]["delta_roc_auc_ci95"][0] for t in targets]
    d_hi = [report["targets"][t]["paired_delta"]["delta_roc_auc_ci95"][1] for t in targets]
    colors = ["#0f766e" if d >= 0 else "#b45309" for d in deltas]
    ax.axvline(0.0, color="#334155", linestyle="--", linewidth=1.1, zorder=1)
    for yi, d, lo, hi, col in zip(y_pos, deltas, d_lo, d_hi, colors):
        ax.plot([lo, hi], [yi, yi], color=col, linewidth=2.0, zorder=2)
        ax.scatter([d], [yi], color=col, s=55, zorder=3)
        ax.text(hi + 0.012, yi, f"{d:+.3f}", va="center", fontsize=8, color="#1e293b")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(targets, fontsize=9)
    lo_lim = min(-0.35, min(d_lo) - 0.06)
    hi_lim = max(0.25, max(d_hi) + 0.10)
    ax.set_xlim(lo_lim, hi_lim)
    ax.set_xlabel("ΔROC-AUC (ADMETify − ADMET-AI)")
    ax.set_title("B. Paired Bootstrap ΔROC-AUC", fontsize=10.5, fontweight="bold")
    ax.grid(axis="x", color="#e2e8f0", linewidth=0.7, zorder=0)

    # Panel C: Matched high-confidence AD (s_max >= 0.45) comparison
    ax = axes[2]
    hc_aucs, all_aucs, ai_hc_aucs, t_lbls = [], [], [], []
    for t in targets:
        hc = report["targets"][t]["ad_stratified"].get("high_confidence", {})
        if hc.get("roc_auc") is not None:
            t_lbls.append(f"{t}\n(n={hc['n']})")
            hc_aucs.append(hc["roc_auc"])
            all_aucs.append(report["targets"][t]["admetify"]["roc_auc"])
            ai_hc_aucs.append(hc.get("admet_ai_roc_auc", report["targets"][t]["admet_ai"]["roc_auc"]))
    xc = np.arange(len(t_lbls))
    wc = 0.26
    ax.bar(xc - wc, all_aucs, width=wc, color="#94a3b8", label="ADMETify (All)", zorder=3)
    ax.bar(xc, hc_aucs, width=wc, color="#0f766e", label="ADMETify (AD≥0.45)", zorder=3)
    ax.bar(xc + wc, ai_hc_aucs, width=wc, color="#475569", label="ADMET-AI (AD≥0.45)", zorder=3)
    ax.axhline(0.50, color="#94a3b8", linestyle=":", linewidth=0.9, zorder=1)
    ax.set_xticks(xc)
    ax.set_xticklabels(t_lbls, fontsize=8)
    ax.set_ylim(0.35, 1.04)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("C. Matched High-Confidence AD (s_max ≥ 0.45)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", color="#e2e8f0", linewidth=0.7, zorder=0)
    ax.legend(frameon=False, fontsize=7.6, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)

    fig.tight_layout(rect=[0, 0.08, 1, 1])
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved comparison figures -> {png_path} & {svg_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run pre-registered double-blind ADMETify vs ADMET-AI benchmark.")
    parser.add_argument("--rebuild-cohort", action="store_true", help="Rebuild frozen cohort even if JSON exists.")
    parser.add_argument("--cohort", type=Path, default=DEFAULT_COHORT_PATH)
    parser.add_argument("--portal-inputs-dir", type=Path, default=DEFAULT_PORTAL_INPUTS_DIR)
    parser.add_argument("--portal-dir", type=Path, default=None, help="Optional folder with web-portal CSV/JSON exports.")
    parser.add_argument("--admet-ai-python", type=str, default=DEFAULT_ADMET_AI_PYTHON)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_RESULTS_JSON)
    parser.add_argument("--out-png", type=Path, default=DEFAULT_FIG_PNG)
    parser.add_argument("--out-svg", type=Path, default=DEFAULT_FIG_SVG)
    args = parser.parse_args()

    registry = QsarModelRegistry.load()
    if registry is None:
        raise RuntimeError("Could not load models/qsar_inhibitors.joblib")

    if args.rebuild_cohort or not args.cohort.exists():
        cohort = build_frozen_cohort(registry, args.cohort)
    else:
        cohort = json.loads(args.cohort.read_text(encoding="utf-8"))
        print(f"Loaded frozen cohort -> {args.cohort}")

    export_portal_inputs(cohort, args.portal_inputs_dir)

    unique_smiles = sorted(
        {r["canonical_smiles"] for tdata in cohort["targets"].values() for r in tdata["records"]}
    )
    all_ai_cols = [spec["admet_ai_col"] for spec in TARGET_SPECS]
    ai_preds = run_batched_admet_ai(args.admet_ai_python, unique_smiles, all_ai_cols)

    targets_report: dict[str, Any] = {}
    adm_scores: dict[tuple[str, str], float] = {}
    ai_scores: dict[tuple[str, str], float] = {}
    adm_thresholds: dict[str, float] = {}
    for spec in TARGET_SPECS:
        target = spec["target"]
        ai_col = spec["admet_ai_col"]
        tdata = cohort["targets"][target]
        records = tdata["records"]
        adm_thr = float(registry.models[target].get("threshold", 0.50))
        adm_thresholds[target] = adm_thr

        ys: list[int] = []
        p_adm: list[float] = []
        p_ai: list[float] = []
        max_sims: list[float] = []
        ad_tiers: list[str] = []
        years: list[int] = []

        for rec in records:
            smi = rec["canonical_smiles"]
            ai_val = ai_preds.get(smi, {}).get(ai_col)
            if ai_val is None or not math.isfinite(float(ai_val)):
                continue
            std = standardize_smiles(smi)
            res = registry.predict_inhibitor_prob(target, std)
            if res is None:
                continue
            ys.append(int(rec["label"]))
            p_adm.append(float(res["probability"]))
            p_ai.append(float(ai_val))
            adm_scores[(target, rec["compound_id"])] = float(res["probability"])
            ai_scores[(target, rec["compound_id"])] = float(ai_val)
            max_sims.append(float(res["max_train_tanimoto"]))
            ad_tiers.append(str(res["ad_confidence_tier"]))
            years.append(int(rec["min_document_year"]))

        y_arr = np.asarray(ys, dtype=np.int32)
        pa_arr = np.asarray(p_adm, dtype=np.float64)
        pi_arr = np.asarray(p_ai, dtype=np.float64)
        sim_arr = np.asarray(max_sims, dtype=np.float64)
        yr_arr = np.asarray(years, dtype=np.int32)
        tier_arr = np.asarray(ad_tiers)

        adm_metrics = _compute_metrics(y_arr, pa_arr, adm_thr)
        ai_metrics = _compute_metrics(y_arr, pi_arr, ADMET_AI_THRESHOLD)
        paired = _paired_bootstrap_delta(y_arr, pa_arr, adm_thr, pi_arr, ADMET_AI_THRESHOLD)

        ad_strat: dict[str, Any] = {}
        for label_name, mask in (
            ("high_confidence", tier_arr == "high_confidence"),
            ("borderline_or_ood", tier_arr != "high_confidence"),
            ("strict_novelty_lt_070", sim_arr < 0.70),
        ):
            if int(np.sum(mask)) >= 6:
                sub = _compute_metrics(y_arr[mask], pa_arr[mask], adm_thr)
                sub_ai = _compute_metrics(y_arr[mask], pi_arr[mask], ADMET_AI_THRESHOLD)
                sub["coverage"] = round(float(np.mean(mask)), 4)
                sub["admet_ai_roc_auc"] = sub_ai.get("roc_auc")
                ad_strat[label_name] = sub

        post_2020_res: dict[str, Any] | None = None
        m20 = yr_arr >= 2020
        if int(np.sum(m20)) >= 20 and len(set(y_arr[m20].tolist())) == 2:
            post_2020_res = {
                "n": int(np.sum(m20)),
                "admetify": _compute_metrics(y_arr[m20], pa_arr[m20], adm_thr),
                "admet_ai": _compute_metrics(y_arr[m20], pi_arr[m20], ADMET_AI_THRESHOLD),
                "paired_delta": _paired_bootstrap_delta(y_arr[m20], pa_arr[m20], adm_thr, pi_arr[m20], ADMET_AI_THRESHOLD),
            }

        targets_report[target] = {
            "admet_ai_col": ai_col,
            "n_evaluated": int(len(y_arr)),
            "n_pos": int(np.sum(y_arr == 1)),
            "n_neg": int(np.sum(y_arr == 0)),
            "median_max_tanimoto": round(float(np.median(sim_arr)), 4),
            "admetify": adm_metrics,
            "admet_ai": ai_metrics,
            "paired_delta": paired,
            "ad_stratified": ad_strat,
            "prospective_post_2020": post_2020_res,
        }
        print(
            f"[result] {target:8s} (n={len(y_arr):3d}, med_sim={np.median(sim_arr):.3f}): "
            f"ADMETify AUC={adm_metrics['roc_auc']:.4f} MCC={adm_metrics['mcc']:.4f} Brier={adm_metrics['brier_score']:.4f} ECE={adm_metrics['ece']:.4f} | "
            f"ADMET-AI AUC={ai_metrics['roc_auc']:.4f} MCC={ai_metrics['mcc']:.4f} Brier={ai_metrics['brier_score']:.4f} ECE={ai_metrics['ece']:.4f} | "
            f"ΔAUC={paired['delta_roc_auc']:+.4f} {paired['delta_roc_auc_ci95']}"
        )

    macro = {
        "n_targets": len(targets_report),
        "total_pairs_evaluated": int(sum(d["n_evaluated"] for d in targets_report.values())),
        "admetify_mean_roc_auc": round(float(np.mean([d["admetify"]["roc_auc"] for d in targets_report.values()])), 4),
        "admet_ai_mean_roc_auc": round(float(np.mean([d["admet_ai"]["roc_auc"] for d in targets_report.values()])), 4),
        "admetify_mean_pr_auc": round(float(np.mean([d["admetify"]["pr_auc"] for d in targets_report.values()])), 4),
        "admet_ai_mean_pr_auc": round(float(np.mean([d["admet_ai"]["pr_auc"] for d in targets_report.values()])), 4),
        "admetify_mean_mcc": round(float(np.mean([d["admetify"]["mcc"] for d in targets_report.values()])), 4),
        "admet_ai_mean_mcc": round(float(np.mean([d["admet_ai"]["mcc"] for d in targets_report.values()])), 4),
        "admetify_mean_brier": round(float(np.mean([d["admetify"]["brier_score"] for d in targets_report.values()])), 4),
        "admet_ai_mean_brier": round(float(np.mean([d["admet_ai"]["brier_score"] for d in targets_report.values()])), 4),
        "admetify_mean_ece": round(float(np.mean([d["admetify"]["ece"] for d in targets_report.values()])), 4),
        "admet_ai_mean_ece": round(float(np.mean([d["admet_ai"]["ece"] for d in targets_report.values()])), 4),
        "mean_delta_roc_auc": round(float(np.mean([d["paired_delta"]["delta_roc_auc"] for d in targets_report.values()])), 4),
        "admetify_wins_roc_auc": int(sum(1 for d in targets_report.values() if d["paired_delta"]["delta_roc_auc"] > 0)),
        "admetify_wins_brier": int(sum(1 for d in targets_report.values() if d["admetify"]["brier_score"] < d["admet_ai"]["brier_score"])),
        "admetify_wins_ece": int(sum(1 for d in targets_report.values() if d["admetify"]["ece"] < d["admet_ai"]["ece"])),
    }

    portal_res = _ingest_portal_exports(
        args.portal_dir,
        cohort,
        adm_scores=adm_scores,
        adm_thresholds=adm_thresholds,
        ai_scores=ai_scores,
    )
    report = {
        "protocol_file": "benchmarks/blind_benchmark_protocol.md",
        "cohort_file": str(args.cohort.relative_to(ROOT)),
        "blinding_criteria": {
            "admetify": "max_train_tanimoto < 0.999 against models/qsar_inhibitors.joblib train_fps_bin",
            "admet_ai_tdc": "canonical SMILES and InChIKey[:14] absent from TDC Veith CYP and hERG training files",
            "threshold_policy": "pre-specified a priori (ADMETify training-CV threshold; ADMET-AI 0.50); zero test-set tuning",
            "n_bootstrap": N_BOOTSTRAP,
            "seed": SEED,
        },
        "macro_summary": macro,
        "targets": targets_report,
        "portal_exports": portal_res,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved blind head-to-head report -> {args.out_json}")
    print(f"[macro] {json.dumps(macro)}")

    _plot_comparison(report, args.out_png, args.out_svg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
