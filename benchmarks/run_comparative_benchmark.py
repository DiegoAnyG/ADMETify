"""Run ADMETify (RDKit + admet-ai) and standalone ADMET-AI across the 9-corner stress panel."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.run_external_benchmarks import (  # noqa: E402
    DEFAULT_CACHE_DIR,
    DEFAULT_RESULTS_DIR,
    _compute_binary_metrics,
    ensure_external_datasets,
)
from core.admet_bridge import AdmetBridge  # noqa: E402
from core.chemistry import InvalidSmilesError, standardize_smiles  # noqa: E402
from core.metabolism import simulate_phase1_metabolites  # noqa: E402
from core.mixture_engine import MixtureEngine  # noqa: E402

DEFAULT_PANEL_PATH = ROOT / "benchmarks" / "comparative_stress_panel.json"

STANDALONE_ADMET_AI_COLS: tuple[str, ...] = (
    "BBB_Martins",
    "HIA_Hou",
    "Bioavailability_Ma",
    "Pgp_Broccatelli",
    "hERG",
    "DILI",
    "AMES",
    "ClinTox",
    "LD50_Zhu",
    "SR-ARE",
    "SR-MMP",
    "SR-p53",
    "BRENK_alert",
    "PAINS_alert",
    "CYP1A2_Veith",
    "CYP2C19_Veith",
    "CYP2C9_Veith",
    "CYP2D6_Veith",
    "CYP3A4_Veith",
    "PPBR_AZ",
    "VDss_Lombardo",
)


def _run_standalone_admet_ai(python_bin: str, smiles_list: list[str]) -> dict[str, dict[str, Any]]:
    cols_json = json.dumps(list(STANDALONE_ADMET_AI_COLS))
    marker = "__ADMETIFY_STANDALONE_JSON__:"
    script = (
        "import contextlib, json, math, sys\n"
        f"COLS = {cols_json}\n"
        "smiles_list = json.loads(sys.stdin.read())\n"
        "out = {}\n"
        "with contextlib.redirect_stdout(sys.stderr):\n"
        "    from admet_ai import ADMETModel\n"
        "    m = ADMETModel()\n"
        "    for smi in smiles_list:\n"
        "        try:\n"
        "            res = m.predict(smiles=smi)\n"
        "            row = {}\n"
        "            for c in COLS:\n"
        "                if c in res and res[c] is not None:\n"
        "                    val = float(res[c])\n"
        "                    row[c] = None if not math.isfinite(val) else round(val, 4)\n"
        "            out[smi] = {'ok': True, 'predictions': row}\n"
        "        except Exception as exc:\n"
        "            out[smi] = {'ok': False, 'error': str(exc)}\n"
        f"print({marker!r} + json.dumps(out))\n"
    )
    proc = subprocess.run(
        [python_bin, "-c", script],
        input=json.dumps(smiles_list),
        capture_output=True,
        text=True,
        timeout=600,
        check=True,
    )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(marker):
            return dict(json.loads(line[len(marker) :]))
    raise RuntimeError("Missing JSON marker from standalone admet-ai worker.")


def _run_admet_ai_tdc_reference(
    python_bin: str,
    cache_dir: Path,
) -> dict[str, Any]:
    paths = ensure_external_datasets(cache_dir=cache_dir)
    specs = (
        ("tdc_herg.tab", "hERG", "hERG"),
        ("tdc_pgp.tab", "P-gp", "Pgp_Broccatelli"),
    )
    marker = "__ADMETIFY_TDC_REF__:"
    results: dict[str, Any] = {}
    for fname, label, col_name in specs:
        df = pd.read_csv(paths[fname], sep="\t")
        valid_smis: list[str] = []
        ys: list[int] = []
        for smi, y in zip(df["Drug"], df["Y"]):
            try:
                std = standardize_smiles(str(smi))
            except InvalidSmilesError:
                continue
            if not std.applicability_domain["in_domain"]:
                continue
            valid_smis.append(std.canonical_smiles)
            ys.append(int(y))

        script = (
            "import contextlib, json, math, sys\n"
            "payload = json.loads(sys.stdin.read())\n"
            "smis = payload['smiles']\n"
            "col = payload['col']\n"
            "out = {}\n"
            "with contextlib.redirect_stdout(sys.stderr):\n"
            "    from admet_ai import ADMETModel\n"
            "    m = ADMETModel()\n"
            "    for start in range(0, len(smis), 1024):\n"
            "        chunk = smis[start:start+1024]\n"
            "        res = m.predict(smiles=chunk)\n"
            "        for smi, val in zip(chunk, res[col].tolist()):\n"
            "            out[smi] = None if val is None or not math.isfinite(float(val)) else float(val)\n"
            f"print({marker!r} + json.dumps(out))\n"
        )
        proc = subprocess.run(
            [python_bin, "-c", script],
            input=json.dumps({"smiles": valid_smis, "col": col_name}),
            capture_output=True,
            text=True,
            timeout=600,
            check=True,
        )
        pred_map: dict[str, float] = {}
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith(marker):
                pred_map = json.loads(line[len(marker) :])
                break
        scores = np.array([float(pred_map.get(s, 0.5)) for s in valid_smis], dtype=np.float64)
        y_arr = np.array(ys, dtype=np.int32)
        m = _compute_binary_metrics(y_arr, scores, include_calibration=True)
        results[label] = {
            "n": m["n"],
            "roc_auc": m["roc_auc"],
            "roc_auc_ci95": m["roc_auc_ci95"],
            "pr_auc": m["pr_auc"],
            "mcc": m["mcc"],
            "sensitivity": m["sensitivity"],
            "specificity": m["specificity"],
            "provenance": f"In-distribution TDC Chemprop reference (admet-ai {col_name})",
        }
    return results


def _summarize_engine_eval(ev: dict[str, Any]) -> dict[str, Any]:
    s = ev["summary"]
    in_dom = ev["in_domain_count"] > 0
    cmpd = ev["compounds"][0] if in_dom else ev["out_of_domain_compounds"][0]
    out: dict[str, Any] = {
        "admet_backend": ev["admet_backend"],
        "in_domain": in_dom,
        "highest_organ": s["highest_risk_organ"],
        "max_score": s["max_organ_score"],
        "overall_alert_level": s["overall_alert_level"],
        "organs": {oid: d["score"] for oid, d in ev["organs"].items()},
        "stereochemistry_warnings": ev["stereochemistry_warnings"],
        "applicability_domain_warnings": ev["applicability_domain_warnings"],
        "model_ad_warnings": ev.get("model_ad_warnings", []),
        "simulated_metabolite_count": s["simulated_metabolite_count"],
        "metabolite_hits_count": len(ev.get("metabolite_hits", [])),
    }
    if in_dom:
        out["canonical_smiles"] = cmpd["canonical_smiles"]
        out["bbb_permeability"] = cmpd["admet"]["access_factors"]["bbb_permeability"]
        out["gi_access"] = cmpd["admet"]["access_factors"]["gi_access"]
        out["hepatotoxicity_risk"] = cmpd["admet"]["hepatotoxicity_risk"]
        out["cyp_inhibition_probs"] = cmpd["admet"]["cyp_inhibition_probs"]
        out["pk_properties"] = cmpd["admet"]["pk_properties"]
        out["toxicity_endpoints"] = cmpd["admet"].get("toxicity_endpoints", {})
        out["bioactivation_alerts"] = [a["alert_id"] for a in cmpd["bioactivation_alerts"]]
        out["medchem_alerts"] = [
            f"{a['catalog']}:{a['description']}" for a in cmpd.get("medicinal_chemistry_alerts", [])
        ]
        out["model_ad_summary"] = cmpd.get("model_ad_summary", {})
        out["compound_hits"] = [
            {
                "enzyme": h["enzyme"],
                "action": h["action"],
                "affinity": h["affinity_score"],
                "source": h["source_method"],
                "ad_tier": h.get("ad_confidence_tier"),
            }
            for h in ev["compound_hits"]
        ]
    return out


def run_comparative_benchmark(
    panel_path: Path = DEFAULT_PANEL_PATH,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    admet_python: str | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    include_tdc_ml_ref: bool = True,
) -> dict[str, Any]:
    """Run local ADMETify + standalone ADMET-AI benchmarks across the 22-compound stress panel."""
    panel = json.loads(panel_path.read_text(encoding="utf-8"))
    singles = panel["single_compounds"]

    fb_engine = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False))
    ml_bridge = AdmetBridge(prefer_ml=True, python_executable=admet_python) if admet_python else None
    ml_engine = MixtureEngine(admet_bridge=ml_bridge) if (ml_bridge and ml_bridge.backend_name == "admet_ai") else None

    if ml_bridge is not None and ml_bridge.backend_name == "admet_ai":
        valid_cmpds = []
        for item in singles:
            try:
                std = standardize_smiles(item["smiles"], name=item["name"])
                if std.applicability_domain["in_domain"]:
                    valid_cmpds.append(std)
            except InvalidSmilesError:
                pass
        met_cmpds = [
            met.compound
            for std in valid_cmpds
            for met in simulate_phase1_metabolites(std, max_generations=1, max_metabolites=6)
        ]
        ml_bridge.predict_batch([*valid_cmpds, *met_cmpds])

    standalone_ai: dict[str, dict[str, Any]] = {}
    if admet_python:
        standalone_ai = _run_standalone_admet_ai(admet_python, [c["smiles"] for c in singles])

    compound_results: list[dict[str, Any]] = []
    for item in singles:
        ev_fb = fb_engine.evaluate([(item["name"], item["smiles"])])
        entry: dict[str, Any] = {
            **item,
            "admetify_rdkit": _summarize_engine_eval(ev_fb),
        }
        if ml_engine is not None:
            ev_ml = ml_engine.evaluate([(item["name"], item["smiles"])])
            entry["admetify_with_admet_ai"] = _summarize_engine_eval(ev_ml)
        if item["smiles"] in standalone_ai:
            entry["standalone_admet_ai"] = standalone_ai[item["smiles"]]
        compound_results.append(entry)

    # Contextual ablations
    val_smi = next(c["smiles"] for c in singles if c["name"] == "Valdecoxib")
    apap_smi = next(c["smiles"] for c in singles if c["name"] == "Acetaminophen")
    terf_smi = next(c["smiles"] for c in singles if c["name"] == "Terfenadine")
    val_basal = fb_engine.evaluate([("Valdecoxib", val_smi)], physiological_state="healthy_basal")
    val_infl = fb_engine.evaluate([("Valdecoxib", val_smi)], physiological_state="acute_inflammation")
    apap_5_o = fb_engine.evaluate([("Acetaminophen", apap_smi)], default_dose_mg=5.0, default_route="oral")
    apap_1000_o = fb_engine.evaluate([("Acetaminophen", apap_smi)], default_dose_mg=1000.0, default_route="oral")
    terf_o = fb_engine.evaluate([("Terfenadine", terf_smi)], default_dose_mg=120.0, default_route="oral")
    terf_iv = fb_engine.evaluate([("Terfenadine", terf_smi)], default_dose_mg=120.0, default_route="iv")

    contextual_ablations = {
        "valdecoxib_physiological_state": {
            "basal_heart": val_basal["organs"]["organ-heart"]["score"],
            "inflamed_heart": val_infl["organs"]["organ-heart"]["score"],
            "basal_kidney": val_basal["organs"]["organ-kidney"]["score"],
            "inflamed_kidney": val_infl["organs"]["organ-kidney"]["score"],
        },
        "acetaminophen_ivive_dose": {
            "liver_5mg_oral": apap_5_o["organs"]["organ-liver"]["score"],
            "liver_1000mg_oral": apap_1000_o["organs"]["organ-liver"]["score"],
            "cmax_u_5mg": apap_5_o["compounds"][0]["ivive_exposure"]["systemic_cmax_unbound_uM"],
            "cmax_u_1000mg": apap_1000_o["compounds"][0]["ivive_exposure"]["systemic_cmax_unbound_uM"],
            "portal_1000mg": apap_1000_o["compounds"][0]["ivive_exposure"]["hepatic_portal_inlet_uM"],
        },
        "terfenadine_route_iv_vs_oral": {
            "oral_f": terf_o["compounds"][0]["ivive_exposure"]["oral_bioavailability_f"],
            "iv_f": terf_iv["compounds"][0]["ivive_exposure"]["oral_bioavailability_f"],
            "oral_heart": terf_o["organs"]["organ-heart"]["score"],
            "iv_heart": terf_iv["organs"]["organ-heart"]["score"],
            "oral_cmax_u": terf_o["compounds"][0]["ivive_exposure"]["systemic_cmax_unbound_uM"],
            "iv_cmax_u": terf_iv["compounds"][0]["ivive_exposure"]["systemic_cmax_unbound_uM"],
        },
    }

    mixture_results: list[dict[str, Any]] = []
    for mix in panel["mixtures"]:
        entries = [(c["name"], c["smiles"]) for c in mix["compounds"]]
        res = fb_engine.evaluate(entries)
        mixture_results.append(
            {
                "name": mix["name"],
                "expected_interaction_type": mix["expected_interaction_type"],
                "expected_enzyme": mix["expected_enzyme"],
                "expected_elevated_organ": mix["expected_elevated_organ"],
                "detected_types": sorted({m["type"] for m in res["mixture_interactions"]}),
                "detected_expected": any(
                    m["type"] == mix["expected_interaction_type"] and m["enzyme"] == mix["expected_enzyme"]
                    for m in res["mixture_interactions"]
                ),
                "elevated_organ_score": res["organs"][mix["expected_elevated_organ"]]["score"],
                "highest_organ": res["summary"]["highest_risk_organ"],
                "max_score": res["summary"]["max_organ_score"],
            }
        )

    tdc_ml_ref: dict[str, Any] = {}
    if include_tdc_ml_ref and admet_python:
        tdc_ml_ref = _run_admet_ai_tdc_reference(admet_python, cache_dir=cache_dir)

    report = {
        "panel_metadata": panel["metadata"],
        "single_compounds": compound_results,
        "contextual_ablations": contextual_ablations,
        "mixtures": mixture_results,
        "admet_ai_tdc_in_distribution_reference": tdc_ml_ref,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / "platform_comparison_local.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ADMETify comparative stress-test benchmark.")
    parser.add_argument("--panel-path", type=Path, default=DEFAULT_PANEL_PATH)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--admet-python", type=str, default=None)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--skip-tdc-ref", action="store_true")
    args = parser.parse_args()

    report = run_comparative_benchmark(
        panel_path=args.panel_path,
        results_dir=args.results_dir,
        admet_python=args.admet_python,
        cache_dir=args.cache_dir,
        include_tdc_ml_ref=not args.skip_tdc_ref,
    )
    print(f"Evaluated {len(report['single_compounds'])} single compounds and {len(report['mixtures'])} mixtures.")
    for item in report["single_compounds"]:
        fb = item["admetify_rdkit"]
        print(
            f"  {item['name']:20s} | ADMETify={fb['highest_organ']} ({fb['max_score']:.2f}, {fb['overall_alert_level']}) "
            f"| bio={fb.get('bioactivation_alerts', [])}"
        )


if __name__ == "__main__":
    main()
