#!/usr/bin/env python3
"""Evaluate ADMETify v1.0.0 unmodified across 22 real-world clinical drug combinations."""

from __future__ import annotations

import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from rdkit import Chem
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.admet_bridge import AdmetBridge  # noqa: E402
from core.mixture_engine import MixtureEngine  # noqa: E402
from core.qsar import bootstrap_roc_auc_ci  # noqa: E402

PANEL_PATH = ROOT / "benchmarks" / "clinical_combinations_panel.json"
OUT_PATH = ROOT / "benchmarks" / "results" / "clinical_combinations_audit.json"
_COOH_PATTERN = Chem.MolFromSmarts("[CX3](=O)[OX2H1]")


def _short_organ(oid: str) -> str:
    return oid.replace("organ-", "")


def main() -> int:
    panel = json.loads(PANEL_PATH.read_text(encoding="utf-8"))
    regimens = panel["regimens"]

    engine = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False))
    records: list[dict[str, Any]] = []
    carbox_audit: dict[str, dict[str, Any]] = {}

    inflated_driver_counts: Counter[tuple[str, str, str]] = Counter()
    inflated_by_organ: Counter[str] = Counter()
    false_critical_regimens: list[str] = []

    for reg in regimens:
        dosed_res = engine.evaluate(reg["compounds"])
        nodose_inputs = [{"name": c["name"], "smiles": c["smiles"]} for c in reg["compounds"]]
        nodose_res = engine.evaluate(nodose_inputs)

        assert dosed_res["compound_count"] == len(reg["compounds"]), reg["id"]
        assert dosed_res["in_domain_count"] == len(reg["compounds"]), reg["id"]

        organs = dosed_res["organs"]
        ranked_organs = sorted(organs.keys(), key=lambda oid: (-organs[oid]["score"], oid))
        top1 = ranked_organs[0]
        top2 = set(ranked_organs[:2])

        unlikely_high: list[dict[str, Any]] = []
        for oid in reg["clinically_unlikely_organs"]:
            score = float(organs[oid]["score"])
            if score >= 0.50:
                inflated_by_organ[oid] += 1
                top_drivers = [
                    {
                        "enzyme": c["enzyme"],
                        "rule": c["rule"],
                        "contribution": c["contribution"],
                        "compounds": c["compounds"],
                        "ad_tier": c.get("ad_confidence_tier", "n/a"),
                    }
                    for c in organs[oid]["contributions"][:3]
                ]
                for d in top_drivers:
                    if d["contribution"] >= 0.15:
                        inflated_driver_counts[(oid, d["enzyme"], d["rule"])] += 1
                unlikely_high.append({"organ_id": oid, "score": score, "top_drivers": top_drivers})

        if reg["clinical_tier"] == "safe_standard_of_care" and dosed_res["summary"]["max_organ_score"] >= 0.75:
            false_critical_regimens.append(reg["id"])

        for cmpd_out in dosed_res["compounds"]:
            smi = cmpd_out["canonical_smiles"]
            mol = Chem.MolFromSmiles(smi)
            if mol is not None and mol.HasSubstructMatch(_COOH_PATTERN) and cmpd_out["name"] not in carbox_audit:
                carbox_audit[cmpd_out["name"]] = {
                    "canonical_smiles": smi,
                    "logp": cmpd_out["descriptors"]["logp"],
                    "tpsa": cmpd_out["descriptors"]["tpsa"],
                    "bbb_permeability": cmpd_out["admet"]["access_factors"]["bbb_permeability"],
                    "fup": cmpd_out["admet"]["pk_properties"]["fraction_unbound_plasma"],
                    "vdss_l_per_kg": cmpd_out["admet"]["pk_properties"]["vdss_l_per_kg"],
                    "ivive_vdss_l": cmpd_out["ivive_exposure"]["vdss_l"],
                }

        ddi_types = [m["type"] for m in dosed_res["mixture_interactions"]]
        records.append(
            {
                "id": reg["id"],
                "name": reg["name"],
                "clinical_tier": reg["clinical_tier"],
                "expected_primary_organs": reg["expected_primary_organs"],
                "clinically_unlikely_organs": reg["clinically_unlikely_organs"],
                "top1_organ": top1,
                "top2_organs": sorted(top2),
                "expected_in_top1": top1 in reg["expected_primary_organs"],
                "expected_in_top2": bool(top2 & set(reg["expected_primary_organs"])),
                "dosed_max_score": dosed_res["summary"]["max_organ_score"],
                "dosed_alert_level": dosed_res["summary"]["overall_alert_level"],
                "nodose_max_score": nodose_res["summary"]["max_organ_score"],
                "organs": {oid: organs[oid]["score"] for oid in sorted(organs)},
                "nodose_organs": {oid: nodose_res["organs"][oid]["score"] for oid in sorted(organs)},
                "ddi_count": len(dosed_res["mixture_interactions"]),
                "ddi_types": ddi_types,
                "conflict_count": dosed_res["summary"]["conflict_count"],
                "induction_count": dosed_res["summary"]["induction_interaction_count"],
                "metabolite_count": dosed_res["summary"]["simulated_metabolite_count"],
                "unlikely_high": unlikely_high,
            }
        )

    by_tier: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_tier[r["clinical_tier"]].append(r)

    safe_vs_contra = [r for r in records if r["clinical_tier"] in ("safe_standard_of_care", "high_risk_contraindicated")]
    y_true = [1 if r["clinical_tier"] == "high_risk_contraindicated" else 0 for r in safe_vs_contra]
    s_max_dosed = [r["dosed_max_score"] for r in safe_vs_contra]
    s_max_nodose = [r["nodose_max_score"] for r in safe_vs_contra]
    s_ddi_count = [r["ddi_count"] for r in safe_vs_contra]
    s_conflict_ind = [r["conflict_count"] + r["induction_count"] for r in safe_vs_contra]
    auc_max_dosed = float(roc_auc_score(y_true, s_max_dosed))
    auc_max_nodose = float(roc_auc_score(y_true, s_max_nodose))
    auc_ddi_count = float(roc_auc_score(y_true, s_ddi_count))
    auc_conflict_ind = float(roc_auc_score(y_true, s_conflict_ind))
    ci_max_dosed = bootstrap_roc_auc_ci(y_true, s_max_dosed, n_bootstrap=2000, seed=42)
    ci_max_nodose = bootstrap_roc_auc_ci(y_true, s_max_nodose, n_bootstrap=2000, seed=42)
    ci_ddi_count = bootstrap_roc_auc_ci(y_true, s_ddi_count, n_bootstrap=2000, seed=42)
    ci_conflict_ind = bootstrap_roc_auc_ci(y_true, s_conflict_ind, n_bootstrap=2000, seed=42)

    summary = {
        "total_regimens": len(records),
        "tier_counts": {k: len(v) for k, v in by_tier.items()},
        "mean_dosed_max_score_by_tier": {
            k: round(statistics.mean(r["dosed_max_score"] for r in v), 4) for k, v in by_tier.items()
        },
        "mean_nodose_max_score_by_tier": {
            k: round(statistics.mean(r["nodose_max_score"] for r in v), 4) for k, v in by_tier.items()
        },
        "mean_ddi_count_by_tier": {
            k: round(statistics.mean(r["ddi_count"] for r in v), 2) for k, v in by_tier.items()
        },
        "safe_false_critical_count": len(false_critical_regimens),
        "safe_false_critical_rate": round(len(false_critical_regimens) / len(by_tier["safe_standard_of_care"]), 4),
        "safe_false_critical_ids": false_critical_regimens,
        "roc_auc_safe_vs_contraindicated": {
            "dosed_max_organ_score": round(auc_max_dosed, 4),
            "nodose_max_organ_score": round(auc_max_nodose, 4),
            "total_ddi_count": round(auc_ddi_count, 4),
            "conflict_plus_induction_ddi_count": round(auc_conflict_ind, 4),
        },
        "roc_auc_safe_vs_contraindicated_ci95": {
            "dosed_max_organ_score": ci_max_dosed,
            "nodose_max_organ_score": ci_max_nodose,
            "total_ddi_count": ci_ddi_count,
            "conflict_plus_induction_ddi_count": ci_conflict_ind,
        },
        "n_bootstrap": 2000,
        "expected_top1_rate": round(sum(r["expected_in_top1"] for r in records) / len(records), 4),
        "expected_top2_rate": round(sum(r["expected_in_top2"] for r in records) / len(records), 4),
        "unlikely_organ_ge_050_counts": dict(inflated_by_organ),
        "top_unlikely_drivers": [
            {"organ": oid, "enzyme": enz, "rule": rule, "regimen_hits": cnt}
            for (oid, enz, rule), cnt in inflated_driver_counts.most_common(12)
        ],
        "carboxylic_acid_pk_audit": carbox_audit,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps({"summary": summary, "regimens": records}, indent=2), encoding="utf-8")

    print("=== ADMETify v1.0.0 Unmodified Multi-Drug Combinations Audit (n=22) ===")
    print("Mean Max Organ Score (dosed) :", summary["mean_dosed_max_score_by_tier"])
    print("Mean Max Organ Score (no-dose):", summary["mean_nodose_max_score_by_tier"])
    print("Mean DDI Count by Tier       :", summary["mean_ddi_count_by_tier"])
    print(f"Safe-Group CRITICAL Rate     : {len(false_critical_regimens)}/{len(by_tier['safe_standard_of_care'])} ({summary['safe_false_critical_rate']*100:.1f}%) -> {false_critical_regimens}")
    print("Safe vs Contraindicated AUC  :", summary["roc_auc_safe_vs_contraindicated"])
    print(f"Primary Organ Top1 / Top2    : {summary['expected_top1_rate']*100:.1f}% / {summary['expected_top2_rate']*100:.1f}%")
    print("Unlikely Organ >=0.50 counts :", summary["unlikely_organ_ge_050_counts"])
    print("Top Unlikely Organ Drivers   :")
    for item in summary["top_unlikely_drivers"]:
        print(f"  {item['regimen_hits']:2d}x | {item['organ']:12s} | {item['enzyme']:10s} | {item['rule']}")
    print("\n--- Per-Regimen Matrix (Dosed) ---")
    for r in records:
        o = r["organs"]
        u_str = ",".join(f"{_short_organ(u['organ_id'])}={u['score']:.2f}" for u in r["unlikely_high"]) or "-"
        print(
            f"[{r['clinical_tier'][:4].upper()}] {r['name']:58s} | Max={r['dosed_max_score']:.2f} ({r['dosed_alert_level']:8s}) "
            f"| GI={o['organ-gi']:.2f} Liv={o['organ-liver']:.2f} Lun={o['organ-lungs']:.2f} Brn={o['organ-brain']:.2f} Kid={o['organ-kidney']:.2f} Hrt={o['organ-heart']:.2f} "
            f"| DDI={r['ddi_count']}(c={r['conflict_count']},i={r['induction_count']}) | Top1={_short_organ(r['top1_organ'])} | Unlikely>=0.50: {u_str}"
        )
    print("\n--- Carboxylic Acid pH 7.4 Heuristic Audit ---")
    for cname, cv in carbox_audit.items():
        print(f"  {cname:16s} | logP={cv['logp']:5.2f} TPSA={cv['tpsa']:5.1f} | BBB={cv['bbb_permeability']:.2f} fu,p={cv['fup']:.3f} Vdss={cv['vdss_l_per_kg']:.2f} L/kg ({cv['ivive_vdss_l']:.1f} L)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
