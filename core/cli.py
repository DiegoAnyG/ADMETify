"""Headless standalone command-line interface for ADMETify (zero Streamlit dependency)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from rdkit import Chem, RDLogger

from app.svg_renderer import render_body_map_svg
from core.admet_bridge import AdmetBridge
from core.chemistry import standardize_batch
from core.ify_format import build_ify_payload, load_ify, save_ify
from core.ivive import SUPPORTED_ROUTES
from core.mixture_engine import DEFAULT_SIMILARITY_THRESHOLD, ENGINE_VERSION, MixtureEngine
from core.physiology import PHYSIOLOGICAL_STATES


def _parse_smiles_spec(raw_item: str, fallback_idx: int) -> str | tuple[str, str]:
    """Parse a single SMILES specification supporting 'Name, SMILES', 'Name\\tSMILES', 'Name:SMILES', or SMILES."""
    stripped = raw_item.strip()
    if "\t" in stripped:
        name, smiles = stripped.split("\t", 1)
        if name.strip() and smiles.strip():
            return (name.strip(), smiles.strip())
    if "," in stripped:
        name, smiles = stripped.split(",", 1)
        if name.strip() and smiles.strip():
            return (name.strip(), smiles.strip())
    if ":" in stripped:
        RDLogger.DisableLog("rdApp.error")
        try:
            whole_valid = Chem.MolFromSmiles(stripped) is not None
        finally:
            RDLogger.EnableLog("rdApp.error")
        if not whole_valid:
            left, right = stripped.split(":", 1)
            if left.strip() and right.strip():
                RDLogger.DisableLog("rdApp.error")
                try:
                    right_valid = Chem.MolFromSmiles(right.strip()) is not None
                finally:
                    RDLogger.EnableLog("rdApp.error")
                if right_valid:
                    return (left.strip(), right.strip())
    return stripped


def load_cli_inputs(
    smiles_args: Sequence[str] | None = None,
    input_path: Path | None = None,
) -> list[str | tuple[str, str] | dict[str, Any]]:
    """Load CLI compound specifications from repeatable --smiles flags and/or an input file."""
    entries: list[str | tuple[str, str] | dict[str, Any]] = []
    for raw in smiles_args or ():
        if raw.strip():
            entries.append(_parse_smiles_spec(raw, len(entries)))

    if input_path is not None:
        if not input_path.exists():
            raise FileNotFoundError(f"Input file not found: {input_path}")
        if input_path.suffix.lower() == ".ify":
            ify_doc = load_ify(input_path)
            return [dict(item) for item in ify_doc["inputs"]]
        if input_path.suffix.lower() == ".csv":
            with input_path.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                if reader.fieldnames is None:
                    raise ValueError(f"CSV file is empty: {input_path}")
                col_map = {c.strip().lower(): c for c in reader.fieldnames if c is not None}
                if "smiles" not in col_map:
                    raise ValueError(f"CSV file must contain a 'smiles' column: {input_path}")
                smiles_col = col_map["smiles"]
                name_col = col_map.get("name")
                dose_col = col_map.get("dose_mg") or col_map.get("dose")
                route_col = col_map.get("route")
                for row in reader:
                    smi = (row.get(smiles_col) or "").strip()
                    if not smi:
                        continue
                    item: dict[str, Any] = {"smiles": smi}
                    if name_col and (row.get(name_col) or "").strip():
                        item["name"] = row[name_col].strip()
                    else:
                        item["name"] = f"Compound {len(entries) + 1}"
                    if dose_col and (row.get(dose_col) or "").strip():
                        item["dose_mg"] = float(row[dose_col].strip())
                    if route_col and (row.get(route_col) or "").strip():
                        item["route"] = row[route_col].strip().lower()
                    entries.append(item)
        else:
            for line in input_path.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                entries.append(_parse_smiles_spec(stripped, len(entries)))
    return entries


def _build_summary_rows(evaluations: Sequence[tuple[str, str, dict[str, Any]]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label, mode, ev in evaluations:
        summary = ev["summary"]
        organs = ev["organs"]
        cmpds = ev.get("compounds", [])
        ad_tiers = [c.get("model_ad_summary", {}).get("overall_tier", "N/A") for c in cmpds]
        max_sims = [
            float(c.get("model_ad_summary", {}).get("max_tanimoto_across_panel", 0.0))
            for c in cmpds
        ]
        bio_alerts = sorted(
            {
                a["alert_id"]
                for c in cmpds
                for a in c.get("bioactivation_alerts", [])
            }
        )
        medchem_alerts = sorted(
            {
                f"{a['catalog']}:{a['description']}"
                for c in cmpds
                for a in c.get("medicinal_chemistry_alerts", [])
            }
        )
        exps = [c.get("ivive_exposure", {}) for c in cmpds]
        routes = sorted({str(e.get("route", ev.get("default_route", "oral"))) for e in exps if e})
        doses = [e.get("dose_mg") for e in exps if e.get("dose_mg") is not None]
        cmax_vals = [
            float(e["systemic_cmax_unbound_uM"])
            for e in exps
            if e.get("systemic_cmax_unbound_uM") is not None
        ]
        portal_vals = [
            float(e["hepatic_portal_inlet_uM"])
            for e in exps
            if e.get("hepatic_portal_inlet_uM") is not None
        ]
        rows.append(
            {
                "label": label,
                "mode": mode,
                "physiological_state": summary["physiological_state_id"],
                "route": ";".join(routes) if routes else ev.get("default_route", "oral"),
                "dose_mg": doses[0] if len(doses) == 1 else (";".join(str(d) for d in doses) if doses else ""),
                "highest_organ": summary["highest_risk_organ"],
                "max_score": summary["max_organ_score"],
                "alert_level": summary["overall_alert_level"],
                "ad_tier": ";".join(ad_tiers) if ad_tiers else "N/A",
                "max_train_tanimoto": max(max_sims) if max_sims else 0.0,
                "bioactivation_alerts": ";".join(bio_alerts) or "None",
                "medchem_alerts": ";".join(medchem_alerts) or "None",
                "mixture_interactions": len(ev.get("mixture_interactions", [])),
                "liver_score": organs["organ-liver"]["score"],
                "heart_score": organs["organ-heart"]["score"],
                "kidney_score": organs["organ-kidney"]["score"],
                "brain_score": organs["organ-brain"]["score"],
                "lungs_score": organs["organ-lungs"]["score"],
                "gi_score": organs["organ-gi"]["score"],
                "cmax_unbound_uM": max(cmax_vals) if cmax_vals else "",
                "portal_inlet_uM": max(portal_vals) if portal_vals else "",
            }
        )
    return rows


def _entry_label(item: str | tuple[str, str] | dict[str, Any], index: int) -> str:
    if isinstance(item, tuple) and len(item) == 2:
        return item[0]
    if isinstance(item, dict):
        return str(item.get("name") or item.get("smiles") or f"Compound_{index + 1}")
    return f"Compound_{index + 1}"


def _format_console_report(evaluations: Sequence[tuple[str, str, dict[str, Any]]]) -> str:
    lines: list[str] = [f"ADMETify v{ENGINE_VERSION} — Headless Risk Screening"]
    for label, mode, ev in evaluations:
        s = ev["summary"]
        lines.append(
            f"\n[{mode.upper()}] {label} | state={s['physiological_state_id']} | "
            f"backend={ev['admet_backend']} | top={s['highest_risk_organ_label']} "
            f"({s['max_organ_score']:.4f}, {s['overall_alert_level'].upper()})"
        )
        organ_parts = [
            f"{oid.replace('organ-', '')}={data['score']:.3f}"
            for oid, data in sorted(ev["organs"].items(), key=lambda kv: (-kv[1]["score"], kv[0]))
        ]
        lines.append("  Organs : " + " | ".join(organ_parts))
        for cmpd in ev.get("compounds", []):
            ad = cmpd.get("model_ad_summary", {})
            bio = [a["alert_id"] for a in cmpd.get("bioactivation_alerts", [])]
            med = [f"{a['catalog']}:{a['description']}" for a in cmpd.get("medicinal_chemistry_alerts", [])]
            exp = cmpd.get("ivive_exposure", {})
            exp_str = (
                f" | {exp['route'].upper()} {exp['dose_mg']}mg Cmax,u={exp['systemic_cmax_unbound_uM']}uM "
                f"portal={exp['hepatic_portal_inlet_uM']}uM"
                if exp.get("dose_mg") is not None
                else ""
            )
            lines.append(
                f"  Cmpd   : {cmpd['name']} AD={ad.get('overall_tier', 'N/A')} "
                f"(maxSim={ad.get('max_tanimoto_across_panel', 0.0):.2f})"
                f"{exp_str}"
            )
            if bio:
                lines.append("  Bioact : " + ", ".join(bio))
            if med:
                lines.append("  MedChem: " + ", ".join(med))
        if ev.get("model_ad_warnings"):
            for w in ev["model_ad_warnings"]:
                lines.append("  AD Warn: " + w)
        if ev.get("mixture_interactions"):
            for m in ev["mixture_interactions"]:
                lines.append(f"  DDI    : {m['type']} ({m['enzyme']}): {m['rationale']}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="admetify",
        description="Auditable multi-organ chemical hazard, DDI, and IVIVE screening CLI.",
    )
    parser.add_argument(
        "--smiles",
        action="append",
        default=[],
        help="SMILES string (optionally 'Name:SMILES' or 'Name, SMILES'). Repeatable.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to input .csv (columns: smiles, optional name/dose_mg/route) or .smi/.txt file.",
    )
    parser.add_argument(
        "--mode",
        choices=("mixture", "batch"),
        default="mixture",
        help="Evaluate all inputs together ('mixture') or one by one ('batch').",
    )
    parser.add_argument(
        "--state",
        choices=tuple(PHYSIOLOGICAL_STATES.keys()),
        default="healthy_basal",
        help="Physiological or pathological context state.",
    )
    parser.add_argument("--dose", type=float, default=None, help="Optional daily dose in mg for IVIVE scaling.")
    parser.add_argument("--route", choices=SUPPORTED_ROUTES, default="oral", help="Administration route (oral or iv).")
    parser.add_argument("--admet-python", type=str, default=None, help="Optional Python executable with admet-ai installed.")
    parser.add_argument("--no-ml", action="store_true", help="Disable admet-ai and force deterministic RDKit fallback.")
    parser.add_argument("--no-qsar", action="store_true", help="Disable trained ChEMBL QSAR classifiers (Tanimoto baseline).")
    parser.add_argument("--no-metabolites", action="store_true", help="Disable Phase I metabolite simulation.")
    parser.add_argument("--no-phase2", action="store_true", help="Disable Phase II conjugation detoxification balance.")
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=DEFAULT_SIMILARITY_THRESHOLD,
        help="ECFP4 Tanimoto similarity cutoff.",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Write full evaluation report as JSON.")
    parser.add_argument("--ify-out", type=Path, default=None, help="Write reproducible .ify session snapshot.")
    parser.add_argument("--csv-out", type=Path, default=None, help="Write compact tabular summary as CSV.")
    parser.add_argument("--svg-out", type=Path, default=None, help="Write colored 2D anatomical SVG map (or directory for multi-item batch).")
    parser.add_argument("--quiet", action="store_true", help="Suppress stdout summary report.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning exit status 0 on success."""
    parser = build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    passed_flags = {tok.split("=", 1)[0] for tok in raw_argv if tok.startswith("--")}
    args = parser.parse_args(argv)

    if args.input is not None and args.input.exists() and args.input.suffix.lower() == ".ify":
        ify_doc = load_ify(args.input)
        params = ify_doc.get("parameters", {})
        if "--mode" not in passed_flags and "mode" in ify_doc:
            args.mode = str(ify_doc["mode"])
        if "--state" not in passed_flags and "physiological_state" in params:
            args.state = str(params["physiological_state"])
        if "--dose" not in passed_flags and params.get("default_dose_mg") is not None:
            args.dose = float(params["default_dose_mg"])
        if "--route" not in passed_flags and "default_route" in params:
            args.route = str(params["default_route"])
        if "--no-qsar" not in passed_flags and "use_qsar" in params:
            args.no_qsar = not bool(params["use_qsar"])
        if "--no-metabolites" not in passed_flags and "simulate_metabolites" in params:
            args.no_metabolites = not bool(params["simulate_metabolites"])
        if "--no-phase2" not in passed_flags and "simulate_phase2" in params:
            args.no_phase2 = not bool(params["simulate_phase2"])
        if "--similarity-threshold" not in passed_flags and "similarity_threshold" in params:
            args.similarity_threshold = float(params["similarity_threshold"])

    entries = load_cli_inputs(smiles_args=args.smiles, input_path=args.input)
    if not entries:
        parser.error("Provide at least one compound via --smiles or --input.")

    bridge = AdmetBridge(prefer_ml=not args.no_ml, python_executable=args.admet_python)
    engine = MixtureEngine(
        admet_bridge=bridge,
        similarity_threshold=args.similarity_threshold,
        use_qsar=not args.no_qsar,
        simulate_metabolites=not args.no_metabolites,
        simulate_phase2=not args.no_phase2,
        physiological_state=args.state,
    )

    evaluations: list[tuple[str, str, dict[str, Any]]] = []
    if args.mode == "mixture":
        ev = engine.evaluate(
            entries,
            strict=False,
            default_dose_mg=args.dose,
            default_route=args.route,
        )
        label = " + ".join(_entry_label(it, i) for i, it in enumerate(entries[:4]))
        if len(entries) > 4:
            label += f" (+{len(entries) - 4} more)"
        evaluations.append((label, "mixture", ev))
    else:
        valid_cmpds, _ = standardize_batch(entries)
        in_domain = [c for c in valid_cmpds if c.applicability_domain.get("in_domain", True)]
        if in_domain and bridge.backend_name == "admet_ai":
            bridge.predict_batch(in_domain)
        for idx, item in enumerate(entries):
            ev = engine.evaluate(
                [item],
                strict=False,
                default_dose_mg=args.dose,
                default_route=args.route,
            )
            evaluations.append((_entry_label(item, idx), "batch", ev))

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = (
            evaluations[0][2]
            if args.mode == "mixture"
            else {"mode": "batch", "count": len(evaluations), "results": [ev for _, _, ev in evaluations]}
        )
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if args.ify_out is not None:
        payload = (
            evaluations[0][2]
            if args.mode == "mixture"
            else {"mode": "batch", "count": len(evaluations), "results": [ev for _, _, ev in evaluations]}
        )
        ify_payload = build_ify_payload(
            inputs=entries,
            evaluation=payload,
            mode=args.mode,
            runtime="python_local",
            parameters={
                "physiological_state": args.state,
                "default_dose_mg": args.dose,
                "default_route": args.route,
                "use_qsar": not args.no_qsar,
                "simulate_metabolites": not args.no_metabolites,
                "simulate_phase2": not args.no_phase2,
                "similarity_threshold": args.similarity_threshold,
            },
        )
        save_ify(args.ify_out, ify_payload)

    if args.csv_out is not None:
        rows = _build_summary_rows(evaluations)
        args.csv_out.parent.mkdir(parents=True, exist_ok=True)
        with args.csv_out.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    if args.svg_out is not None:
        if len(evaluations) == 1:
            args.svg_out.parent.mkdir(parents=True, exist_ok=True)
            args.svg_out.write_text(render_body_map_svg(evaluations[0][2]), encoding="utf-8")
        else:
            if args.svg_out.suffix.lower() == ".svg":
                raise ValueError("Pass a directory path (without .svg suffix) to --svg-out in multi-item batch mode.")
            args.svg_out.mkdir(parents=True, exist_ok=True)
            for idx, (label, _, ev) in enumerate(evaluations):
                safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in label).strip("_") or f"item_{idx}"
                (args.svg_out / f"{idx:03d}_{safe}.svg").write_text(render_body_map_svg(ev), encoding="utf-8")

    if not args.quiet:
        print(_format_console_report(evaluations))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
