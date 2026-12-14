"""Out-of-sample scientific benchmark and ADME ablation runner for ADMETify."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rdkit import Chem  # noqa: E402

from core.admet_bridge import AdmetBridge  # noqa: E402
from core.chemistry import standardize_smiles  # noqa: E402
from core.mixture_engine import MixtureEngine, load_subgraph  # noqa: E402

DEFAULT_BENCHMARK_PATH = Path(__file__).resolve().parent / "clinical_controls.json"
DEFAULT_INACTIVES_PATH = Path(__file__).resolve().parent / "chembl_inactives.json"


def _collect_seed_smiles(subgraph: dict[str, Any]) -> set[str]:
    seed: set[str] = set()
    for enz in subgraph["enzymes"]:
        for lig in enz.get("reference_ligands", []):
            std = standardize_smiles(lig["smiles"], name=lig["name"])
            seed.add(std.canonical_smiles)
            seed.add(Chem.MolToSmiles(std.mol, isomericSmiles=False, canonical=True))
    return seed


def check_zero_data_leakage(
    benchmark_data: dict[str, Any],
    subgraph: dict[str, Any],
    inactives_data: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Ensure no benchmark compound (or flat stereoisomer) appears in subgraph ligands."""
    seed_smiles = _collect_seed_smiles(subgraph)
    leaked: list[dict[str, str]] = []

    def _inspect(section: str, name: str, smiles: str) -> None:
        std = standardize_smiles(smiles, name=name)
        flat = Chem.MolToSmiles(std.mol, isomericSmiles=False, canonical=True)
        if std.canonical_smiles in seed_smiles or flat in seed_smiles:
            leaked.append({"section": section, "name": name, "canonical_smiles": std.canonical_smiles})

    for item in benchmark_data["single_positives"]:
        _inspect("single_positives", item["name"], item["smiles"])
    for mix in benchmark_data["mixture_positives"]:
        for cmpd in mix["compounds"]:
            _inspect("mixture_positives", cmpd["name"], cmpd["smiles"])
    for item in benchmark_data["negative_controls"]:
        _inspect("negative_controls", item["name"], item["smiles"])
    for key in ("cns_positive", "peripheral_control"):
        item = benchmark_data["bbb_differential_pair"][key]
        _inspect("bbb_differential_pair", item["name"], item["smiles"])
    for item in benchmark_data["out_of_domain_controls"]:
        _inspect("out_of_domain_controls", item["name"], item["smiles"])
    for item in benchmark_data.get("phase1_metabolism_controls", []):
        _inspect("phase1_metabolism_controls", item["name"], item["smiles"])
    for item in inactives_data or []:
        _inspect("chembl_inactives", item["name"], item["smiles"])

    return {"passed": len(leaked) == 0, "leaked_compounds": leaked}


def run_benchmark_suite(
    benchmark_path: Path | str | None = None,
    inactives_path: Path | str | None = None,
    use_qsar: bool = True,
    include_qsar_ablation: bool = True,
) -> dict[str, Any]:
    """Run out-of-sample benchmark controls, BBB ablation, and QSAR vs Tanimoto ablation."""
    target = Path(benchmark_path) if benchmark_path is not None else DEFAULT_BENCHMARK_PATH
    with target.open("r", encoding="utf-8") as handle:
        benchmark_data = json.load(handle)

    inact_target = Path(inactives_path) if inactives_path is not None else DEFAULT_INACTIVES_PATH
    inactives_data: list[dict[str, Any]] = []
    if inact_target.exists():
        inactives_data = json.loads(inact_target.read_text(encoding="utf-8")).get("inactives", [])

    subgraph = load_subgraph()
    engine = MixtureEngine(
        subgraph=subgraph,
        admet_bridge=AdmetBridge(prefer_ml=False),
        use_qsar=use_qsar,
    )
    zero_leakage = check_zero_data_leakage(benchmark_data, subgraph, inactives_data=inactives_data)

    # 1. Single-compound positives
    single_details: list[dict[str, Any]] = []
    enzyme_hits = 0
    top2_hits = 0
    for case in benchmark_data["single_positives"]:
        res = engine.evaluate([(case["name"], case["smiles"])])
        matched_enzyme = any(
            h["enzyme"] == case["expected_enzyme"] and h["action"] == case["expected_action"]
            for h in res["compound_hits"]
        )
        ranked_organs = [
            oid
            for oid, _ in sorted(
                res["organs"].items(),
                key=lambda kv: (-kv[1]["score"], kv[0]),
            )
        ]
        top2 = ranked_organs[:2]
        organ_hit = any(oid in top2 for oid in case["expected_primary_organs"])

        expected_bio = case.get("expected_bioactivation_alert")
        bio_ok = True
        if expected_bio:
            bio_ids = [a["alert_id"] for a in res["compounds"][0]["bioactivation_alerts"]]
            bio_ok = expected_bio in bio_ids

        if matched_enzyme and bio_ok:
            enzyme_hits += 1
        if organ_hit:
            top2_hits += 1

        single_details.append(
            {
                "name": case["name"],
                "expected_enzyme": f"{case['expected_enzyme']} ({case['expected_action']})",
                "matched_enzyme": matched_enzyme and bio_ok,
                "top2_organs": top2,
                "top2_hit": organ_hit,
                "max_score": res["summary"]["max_organ_score"],
            }
        )

    total_single = len(benchmark_data["single_positives"])

    # 2. Mixture positives
    mixture_details: list[dict[str, Any]] = []
    mixture_hits = 0
    for mix in benchmark_data["mixture_positives"]:
        entries = [(c["name"], c["smiles"]) for c in mix["compounds"]]
        res = engine.evaluate(entries)
        detected_rule = any(
            i["type"] == mix["expected_interaction_type"] and i["enzyme"] == mix["expected_enzyme"]
            for i in res["mixture_interactions"]
        )
        elevated_score = res["organs"][mix["expected_elevated_organ"]]["score"]
        passed = detected_rule and elevated_score >= 0.25
        if passed:
            mixture_hits += 1
        mixture_details.append(
            {
                "name": mix["name"],
                "expected_interaction": f"{mix['expected_interaction_type']} ({mix['expected_enzyme']})",
                "detected_rule": detected_rule,
                "elevated_organ": mix["expected_elevated_organ"],
                "elevated_score": elevated_score,
                "passed": passed,
            }
        )
    total_mix = len(benchmark_data["mixture_positives"])

    # 3. Negative controls
    neg_details: list[dict[str, Any]] = []
    true_negatives = 0
    for item in benchmark_data["negative_controls"]:
        res = engine.evaluate([(item["name"], item["smiles"])])
        ok = (
            res["in_domain_count"] == 1
            and res["summary"]["max_organ_score"] < 0.25
            and res["summary"]["bioactivation_alert_count"] == 0
            and res["summary"]["conflict_count"] == 0
        )
        if ok:
            true_negatives += 1
        neg_details.append(
            {
                "name": item["name"],
                "max_organ_score": res["summary"]["max_organ_score"],
                "bioactivation_alerts": res["summary"]["bioactivation_alert_count"],
                "passed": ok,
            }
        )
    total_neg = len(benchmark_data["negative_controls"])

    # 4. Out-of-domain guardrail controls
    ood_details: list[dict[str, Any]] = []
    ood_rejected = 0
    for item in benchmark_data["out_of_domain_controls"]:
        res = engine.evaluate([(item["name"], item["smiles"])])
        excluded = res["out_of_domain_compounds"]
        ok = (
            res["in_domain_count"] == 0
            and len(excluded) == 1
            and set(item["expected_unsupported"]).issubset(
                set(excluded[0]["applicability_domain"]["unsupported_elements"])
            )
        )
        if ok:
            ood_rejected += 1
        ood_details.append(
            {
                "name": item["name"],
                "in_domain_count": res["in_domain_count"],
                "unsupported_elements": (
                    excluded[0]["applicability_domain"]["unsupported_elements"] if excluded else []
                ),
                "passed": ok,
            }
        )
    total_ood = len(benchmark_data["out_of_domain_controls"])

    # 5. BBB differential ablation study (full ADME gates vs use_adme_gates=False)
    cns = benchmark_data["bbb_differential_pair"]["cns_positive"]
    periph = benchmark_data["bbb_differential_pair"]["peripheral_control"]

    full_cns = engine.evaluate([(cns["name"], cns["smiles"])], use_adme_gates=True)
    full_periph = engine.evaluate([(periph["name"], periph["smiles"])], use_adme_gates=True)
    abl_cns = engine.evaluate([(cns["name"], cns["smiles"])], use_adme_gates=False)
    abl_periph = engine.evaluate([(periph["name"], periph["smiles"])], use_adme_gates=False)

    full_cns_brain = full_cns["organs"]["organ-brain"]["score"]
    full_periph_brain = full_periph["organs"]["organ-brain"]["score"]
    abl_cns_brain = abl_cns["organs"]["organ-brain"]["score"]
    abl_periph_brain = abl_periph["organs"]["organ-brain"]["score"]

    full_delta = round(full_cns_brain - full_periph_brain, 4)
    abl_delta = round(abl_cns_brain - abl_periph_brain, 4)

    bbb_ablation = {
        "cns_compound": cns["name"],
        "peripheral_compound": periph["name"],
        "cns_bbb_access": full_cns["compounds"][0]["admet"]["access_factors"]["bbb_permeability"],
        "peripheral_bbb_access": full_periph["compounds"][0]["admet"]["access_factors"]["bbb_permeability"],
        "full_cns_brain_score": full_cns_brain,
        "full_peripheral_brain_score": full_periph_brain,
        "full_brain_score_delta": full_delta,
        "ablated_cns_brain_score": abl_cns_brain,
        "ablated_peripheral_brain_score": abl_periph_brain,
        "ablated_brain_score_delta": abl_delta,
        "ablation_improved_separation": full_delta > abl_delta,
    }

    # 6. Confirmed ChEMBL biochemical inactives (if curated)
    inact_details: list[dict[str, Any]] = []
    inact_true_neg = 0
    for item in inactives_data:
        res = engine.evaluate([(item["name"], item["smiles"])])
        false_hit = any(
            h["enzyme"] == item["target_enzyme"] and h["action"] == "inhibitor"
            for h in res["compound_hits"]
        )
        ok = not false_hit
        if ok:
            inact_true_neg += 1
        inact_details.append(
            {
                "name": item["name"],
                "molecule_chembl_id": item.get("molecule_chembl_id"),
                "target_enzyme": item["target_enzyme"],
                "passed": ok,
            }
        )
    total_inact = len(inactives_data)

    # 7. Phase I metabolism activation / bioactivation benchmark & ablation
    phase1_cases = benchmark_data.get("phase1_metabolism_controls", [])
    phase1_details: list[dict[str, Any]] = []
    phase1_passed = 0
    phase1_without_passed = 0
    for item in phase1_cases:
        res_on = engine.evaluate([(item["name"], item["smiles"])], simulate_metabolites=True)
        res_off = engine.evaluate([(item["name"], item["smiles"])], simulate_metabolites=False)

        exp_met_smi = standardize_smiles(item["expected_metabolite_smiles"]).canonical_smiles
        matched_met = any(
            m["canonical_smiles"] == exp_met_smi and m["rule_id"] == item["expected_rule_id"]
            for m in res_on.get("metabolites", [])
        )

        exp_alert = item.get("expected_new_bioactivation_alert")
        alert_ok = True
        if exp_alert:
            alert_ok = any(
                m["canonical_smiles"] == exp_met_smi
                and exp_alert in m.get("new_bioactivation_alert_ids", [])
                for m in res_on.get("metabolites", [])
            )

        exp_enz = item.get("expected_metabolite_enzyme")
        exp_act = item.get("expected_metabolite_action", "inhibitor")
        enz_ok = True
        if exp_enz:
            enz_ok = any(
                h["canonical_smiles"] == exp_met_smi
                and h["enzyme"] == exp_enz
                and h["action"] == exp_act
                for h in res_on.get("metabolite_hits", [])
            )

        organ_id = item["expected_elevated_organ"]
        score_on = res_on["organs"][organ_id]["score"]
        score_off = res_off["organs"][organ_id]["score"]
        score_ok = score_on > score_off if item.get("requires_metabolism_for_risk") else score_on >= 0.20

        passed_on = matched_met and alert_ok and enz_ok and score_ok
        if passed_on:
            phase1_passed += 1

        # Evaluate without Phase I simulation: parent alone only passes if it already carries
        # the downstream alert/enzyme hit AND elevated score >= 0.20 (pro-drugs/pro-toxicants fail).
        parent_alert_ok = (
            any(a["alert_id"] == exp_alert for a in res_off["compounds"][0]["bioactivation_alerts"])
            if exp_alert
            else True
        )
        parent_enz_ok = (
            any(h["enzyme"] == exp_enz and h["action"] == exp_act for h in res_off["compound_hits"])
            if exp_enz
            else True
        )
        if parent_alert_ok and parent_enz_ok and score_off >= 0.20:
            phase1_without_passed += 1

        phase1_details.append(
            {
                "name": item["name"],
                "expected_rule": item["expected_rule_id"],
                "matched_metabolite": matched_met,
                "matched_new_alert": alert_ok,
                "matched_metabolite_enzyme": enz_ok,
                "organ": organ_id,
                "score_with_metabolism": score_on,
                "score_without_metabolism": score_off,
                "passed": passed_on,
            }
        )

    total_phase1 = len(phase1_cases)
    phase1_rate = round(phase1_passed / total_phase1, 4) if total_phase1 else None
    phase1_off_rate = round(phase1_without_passed / total_phase1, 4) if total_phase1 else None
    phase1_summary = (
        {
            "total": total_phase1,
            "detected": phase1_passed,
            "detection_rate": phase1_rate,
            "without_metabolism_rate": phase1_off_rate,
            "ablation_gain": round(phase1_rate - phase1_off_rate, 4)
            if (phase1_rate is not None and phase1_off_rate is not None)
            else None,
            "details": phase1_details,
        }
        if total_phase1
        else None
    )

    qsar_ablation: dict[str, Any] | None = None
    if include_qsar_ablation and use_qsar:
        baseline = run_benchmark_suite(
            benchmark_path=target,
            inactives_path=inact_target,
            use_qsar=False,
            include_qsar_ablation=False,
        )
        qsar_spec = round(inact_true_neg / total_inact, 4) if total_inact else None
        base_spec = baseline["chembl_inactives"]["specificity"]
        qsar_ablation = {
            "qsar_models_loaded": len(engine.qsar_registry.models) if engine.qsar_registry else 0,
            "qsar_single_sensitivity": round(enzyme_hits / total_single, 4),
            "tanimoto_single_sensitivity": baseline["single_positives"]["sensitivity"],
            "qsar_mixture_rate": round(mixture_hits / total_mix, 4),
            "tanimoto_mixture_rate": baseline["mixture_positives"]["detection_rate"],
            "qsar_chembl_inactive_specificity": qsar_spec,
            "tanimoto_chembl_inactive_specificity": base_spec,
            "specificity_gain": (
                round(qsar_spec - base_spec, 4)
                if (qsar_spec is not None and base_spec is not None)
                else None
            ),
        }

    # 8. Physiological state ablation (Valdecoxib basal vs. acute inflammation)
    val_case = next((c for c in benchmark_data["single_positives"] if c["name"] == "Valdecoxib"), None)
    phys_ablation: dict[str, Any] | None = None
    if val_case is not None:
        val_basal = engine.evaluate([(val_case["name"], val_case["smiles"])], physiological_state="healthy_basal")
        val_infl = engine.evaluate([(val_case["name"], val_case["smiles"])], physiological_state="acute_inflammation")
        infl_ranked = [
            oid
            for oid, _ in sorted(
                val_infl["organs"].items(),
                key=lambda kv: (-kv[1]["score"], kv[0]),
            )
        ]
        k_basal = val_basal["organs"]["organ-kidney"]["score"]
        k_infl = val_infl["organs"]["organ-kidney"]["score"]
        h_basal = val_basal["organs"]["organ-heart"]["score"]
        h_infl = val_infl["organs"]["organ-heart"]["score"]
        phys_ablation = {
            "compound": val_case["name"],
            "kidney_basal": k_basal,
            "kidney_inflamed": k_infl,
            "kidney_delta": round(k_infl - k_basal, 4),
            "heart_basal": h_basal,
            "heart_inflamed": h_infl,
            "heart_delta": round(h_infl - h_basal, 4),
            "inflamed_top4_organs": infl_ranked[:4],
            "cardiorenal_outranks_basal_lungs": (
                h_infl > val_infl["organs"]["organ-lungs"]["score"]
                and k_infl > val_infl["organs"]["organ-lungs"]["score"]
            ),
        }

    ivive_ablation: dict[str, Any] | None = None
    if include_qsar_ablation:
        apap = ("Acetaminophen", "CC(=O)Nc1ccc(O)cc1")
        apap_low = engine.evaluate([apap], default_dose_mg=5.0, default_route="oral")
        apap_high = engine.evaluate([apap], default_dose_mg=1000.0, default_route="oral")
        apap_iv = engine.evaluate([apap], default_dose_mg=500.0, default_route="iv")
        apap_oral_500 = engine.evaluate([apap], default_dose_mg=500.0, default_route="oral")
        exp_oral_500 = apap_oral_500["compounds"][0]["ivive_exposure"]
        exp_iv_500 = apap_iv["compounds"][0]["ivive_exposure"]
        liver_low = float(apap_low["organs"]["organ-liver"]["score"])
        liver_high = float(apap_high["organs"]["organ-liver"]["score"])
        ivive_ablation = {
            "compound": "Acetaminophen",
            "liver_score_5mg_oral": liver_low,
            "liver_score_1000mg_oral": liver_high,
            "liver_dose_delta": round(liver_high - liver_low, 4),
            "oral_500mg_f": exp_oral_500["oral_bioavailability_f"],
            "iv_500mg_f": exp_iv_500["oral_bioavailability_f"],
            "oral_500mg_cmax_u_uM": exp_oral_500["systemic_cmax_unbound_uM"],
            "iv_500mg_cmax_u_uM": exp_iv_500["systemic_cmax_unbound_uM"],
            "oral_500mg_portal_uM": exp_oral_500["hepatic_portal_inlet_uM"],
            "iv_500mg_portal_uM": exp_iv_500["hepatic_portal_inlet_uM"],
            "route_and_dose_physics_consistent": (
                liver_high > liver_low
                and exp_iv_500["oral_bioavailability_f"] == 1.0
                and exp_iv_500["systemic_cmax_unbound_uM"] > exp_oral_500["systemic_cmax_unbound_uM"]
                and exp_oral_500["hepatic_portal_inlet_uM"] > exp_oral_500["systemic_cmax_unbound_uM"]
            ),
        }

    return {
        "data_status": engine.subgraph["_metadata"]["data_status"],
        "admet_backend": engine.admet_bridge.backend_name,
        "use_qsar": use_qsar,
        "zero_leakage": zero_leakage,
        "single_positives": {
            "total": total_single,
            "enzyme_detected": enzyme_hits,
            "sensitivity": round(enzyme_hits / total_single, 4),
            "top2_organ_hits": top2_hits,
            "top2_organ_accuracy": round(top2_hits / total_single, 4),
            "details": single_details,
        },
        "mixture_positives": {
            "total": total_mix,
            "detected": mixture_hits,
            "detection_rate": round(mixture_hits / total_mix, 4),
            "details": mixture_details,
        },
        "negative_controls": {
            "total": total_neg,
            "true_negatives": true_negatives,
            "specificity": round(true_negatives / total_neg, 4),
            "details": neg_details,
        },
        "chembl_inactives": {
            "total": total_inact,
            "true_negatives": inact_true_neg,
            "specificity": round(inact_true_neg / total_inact, 4) if total_inact else None,
            "details": inact_details,
        },
        "out_of_domain": {
            "total": total_ood,
            "rejected": ood_rejected,
            "rejection_rate": round(ood_rejected / total_ood, 4),
            "details": ood_details,
        },
        "bbb_ablation": bbb_ablation,
        "qsar_ablation": qsar_ablation,
        "phase1_metabolism": phase1_summary,
        "physiological_state_ablation": phys_ablation,
        "ivive_exposure_ablation": ivive_ablation,
    }


def _print_report(report: dict[str, Any]) -> None:
    print("=== ADMETify Out-of-Sample Scientific Benchmark ===")
    print(f"Subgraph status : {report['data_status']}")
    print(f"ADMET backend   : {report['admet_backend']} | QSAR active: {report['use_qsar']}")
    print(f"Zero leakage    : {'PASS' if report['zero_leakage']['passed'] else 'FAIL'}")
    sp = report["single_positives"]
    print(
        f"Single positives: {sp['enzyme_detected']}/{sp['total']} enzyme sensitivity "
        f"({sp['sensitivity']:.1%}) | {sp['top2_organ_hits']}/{sp['total']} Top-2 organ accuracy "
        f"({sp['top2_organ_accuracy']:.1%})"
    )
    mp = report["mixture_positives"]
    print(f"Mixture DDI/ind : {mp['detected']}/{mp['total']} ({mp['detection_rate']:.1%})")
    nc = report["negative_controls"]
    print(f"Negative ctrls  : {nc['true_negatives']}/{nc['total']} specificity ({nc['specificity']:.1%})")
    ci = report.get("chembl_inactives", {})
    if ci.get("total"):
        print(
            f"ChEMBL inactives: {ci['true_negatives']}/{ci['total']} target specificity "
            f"({ci['specificity']:.1%})"
        )
    ood = report["out_of_domain"]
    print(f"Out-of-domain   : {ood['rejected']}/{ood['total']} rejected ({ood['rejection_rate']:.1%})")
    ab = report["bbb_ablation"]
    print(
        f"BBB ablation    : full delta={ab['full_brain_score_delta']:+.4f} "
        f"({ab['cns_compound']}={ab['full_cns_brain_score']:.2f} vs "
        f"{ab['peripheral_compound']}={ab['full_peripheral_brain_score']:.2f}) | "
        f"ablated delta={ab['ablated_brain_score_delta']:+.4f} | "
        f"improved={ab['ablation_improved_separation']}"
    )
    qa = report.get("qsar_ablation")
    if qa:
        gain_str = f"{qa['specificity_gain']:+.1%}" if qa["specificity_gain"] is not None else "N/A"
        print(
            f"QSAR vs Tanimoto: ChEMBL inactive specificity "
            f"{qa['qsar_chembl_inactive_specificity']:.1%} vs "
            f"{qa['tanimoto_chembl_inactive_specificity']:.1%} ({gain_str}) | "
            f"Single sens {qa['qsar_single_sensitivity']:.1%} vs "
            f"{qa['tanimoto_single_sensitivity']:.1%} | "
            f"Mix {qa['qsar_mixture_rate']:.1%} vs {qa['tanimoto_mixture_rate']:.1%}"
        )
    p1 = report.get("phase1_metabolism")
    if p1:
        p1_gain = f"{p1['ablation_gain']:+.1%}" if p1["ablation_gain"] is not None else "N/A"
        print(
            f"Phase I metab.  : {p1['detected']}/{p1['total']} ({p1['detection_rate']:.1%}) | "
            f"without metabolism {p1['without_metabolism_rate']:.1%} ({p1_gain})"
        )
    pa = report.get("physiological_state_ablation")
    if pa:
        print(
            f"Phys. state abl.: {pa['compound']} acute_inflammation "
            f"kidney {pa['kidney_basal']:.2f}->{pa['kidney_inflamed']:.2f} ({pa['kidney_delta']:+.2f}), "
            f"heart {pa['heart_basal']:.2f}->{pa['heart_inflamed']:.2f} ({pa['heart_delta']:+.2f}), "
            f"top4={pa['inflamed_top4_organs']}"
        )
    ia = report.get("ivive_exposure_ablation")
    if ia:
        print(
            f"IVIVE ablation  : {ia['compound']} liver 5mg->{ia['liver_score_5mg_oral']:.2f} vs "
            f"1000mg->{ia['liver_score_1000mg_oral']:.2f} ({ia['liver_dose_delta']:+.2f}) | "
            f"500mg IV Cmax,u={ia['iv_500mg_cmax_u_uM']:.2f}uM > Oral Cmax,u={ia['oral_500mg_cmax_u_uM']:.2f}uM | "
            f"Oral portal={ia['oral_500mg_portal_uM']:.2f}uM"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ADMETify out-of-sample scientific benchmarks.")
    parser.add_argument("--benchmark-file", type=Path, default=DEFAULT_BENCHMARK_PATH)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    report = run_benchmark_suite(args.benchmark_file)
    _print_report(report)
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
