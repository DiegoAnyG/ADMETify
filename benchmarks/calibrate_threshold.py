"""Empirical similarity-threshold calibration sweep for ADMETify."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.run_benchmarks import DEFAULT_BENCHMARK_PATH, DEFAULT_INACTIVES_PATH  # noqa: E402
from core.admet_bridge import AdmetBridge  # noqa: E402
from core.mixture_engine import MixtureEngine, load_subgraph  # noqa: E402

DEFAULT_THRESHOLDS: tuple[float, ...] = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60)


def sweep_thresholds(
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
    benchmark_path: Path = DEFAULT_BENCHMARK_PATH,
    inactives_path: Path = DEFAULT_INACTIVES_PATH,
) -> list[dict[str, Any]]:
    """Evaluate sensitivity, specificity, and macro-F1 across ECFP4 Tanimoto thresholds."""
    benchmark_data = json.loads(benchmark_path.read_text(encoding="utf-8"))
    inactives_data = (
        json.loads(inactives_path.read_text(encoding="utf-8")).get("inactives", [])
        if inactives_path.exists()
        else []
    )
    subgraph = load_subgraph()
    bridge = AdmetBridge(prefer_ml=False)

    results: list[dict[str, Any]] = []
    for thr in thresholds:
        engine = MixtureEngine(
            subgraph=subgraph,
            admet_bridge=bridge,
            similarity_threshold=thr,
            use_qsar=False,
        )

        sp_hits = 0
        top2_hits = 0
        for case in benchmark_data["single_positives"]:
            res = engine.evaluate([(case["name"], case["smiles"])])
            matched = any(
                h["enzyme"] == case["expected_enzyme"] and h["action"] == case["expected_action"]
                for h in res["compound_hits"]
            )
            ranked = [
                oid
                for oid, _ in sorted(
                    res["organs"].items(),
                    key=lambda kv: (-kv[1]["score"], kv[0]),
                )
            ]
            if matched:
                sp_hits += 1
            if any(oid in ranked[:2] for oid in case["expected_primary_organs"]):
                top2_hits += 1

        mix_hits = 0
        for mix in benchmark_data["mixture_positives"]:
            entries = [(c["name"], c["smiles"]) for c in mix["compounds"]]
            res = engine.evaluate(entries)
            detected = any(
                i["type"] == mix["expected_interaction_type"] and i["enzyme"] == mix["expected_enzyme"]
                for i in res["mixture_interactions"]
            )
            if detected and res["organs"][mix["expected_elevated_organ"]]["score"] >= 0.25:
                mix_hits += 1

        neg_ok = 0
        for item in benchmark_data["negative_controls"]:
            res = engine.evaluate([(item["name"], item["smiles"])])
            if (
                res["summary"]["max_organ_score"] < 0.25
                and res["summary"]["bioactivation_alert_count"] == 0
            ):
                neg_ok += 1

        inact_ok = 0
        for item in inactives_data:
            res = engine.evaluate([(item["name"], item["smiles"])])
            false_hit = any(
                h["enzyme"] == item["target_enzyme"] and h["action"] == "inhibitor"
                for h in res["compound_hits"]
            )
            if not false_hit:
                inact_ok += 1

        total_pos = len(benchmark_data["single_positives"]) + len(benchmark_data["mixture_positives"])
        tp = sp_hits + mix_hits
        fn = total_pos - tp
        total_neg = len(benchmark_data["negative_controls"]) + len(inactives_data)
        tn = neg_ok + inact_ok
        fp = total_neg - tn

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        results.append(
            {
                "threshold": round(thr, 2),
                "single_sensitivity": round(sp_hits / len(benchmark_data["single_positives"]), 4),
                "top2_organ_accuracy": round(top2_hits / len(benchmark_data["single_positives"]), 4),
                "mixture_detection_rate": round(mix_hits / len(benchmark_data["mixture_positives"]), 4),
                "benign_specificity": round(neg_ok / len(benchmark_data["negative_controls"]), 4),
                "chembl_inactive_specificity": (
                    round(inact_ok / len(inactives_data), 4) if inactives_data else 1.0
                ),
                "f1_score": round(f1, 4),
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate ECFP4 Tanimoto threshold.")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    rows = sweep_thresholds()
    print("=== ADMETify Similarity Threshold Calibration ===")
    print(
        f"{'Thr':>5s} | {'SingleSens':>10s} | {'Top2Acc':>8s} | {'MixRate':>8s} | "
        f"{'BenignSpec':>10s} | {'ChEMBLInactSpec':>15s} | {'F1':>6s}"
    )
    print("-" * 78)
    for r in rows:
        print(
            f"{r['threshold']:5.2f} | {r['single_sensitivity']:10.1%} | "
            f"{r['top2_organ_accuracy']:8.1%} | {r['mixture_detection_rate']:8.1%} | "
            f"{r['benign_specificity']:10.1%} | {r['chembl_inactive_specificity']:15.1%} | "
            f"{r['f1_score']:6.3f}"
        )
    best = max(rows, key=lambda r: (r["f1_score"], -abs(r["threshold"] - 0.25)))
    print(f"Recommended threshold by F1: {best['threshold']:.2f} (F1={best['f1_score']:.3f})")
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
