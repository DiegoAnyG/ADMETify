"""Lightweight Streamlit UI for holistic multi-organ chemical and mixture screening."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.presets import DEFAULT_PRESET_NAME, PRESET_EXAMPLES, parse_smiles_text  # noqa: E402
from app.svg_renderer import RISK_LEGEND, render_body_map_svg  # noqa: E402
from core.admet_bridge import AdmetBridge  # noqa: E402
from core.chemistry import compute_3d_shape_descriptors  # noqa: E402
from core.ivive import SUPPORTED_ROUTES  # noqa: E402
from core.mixture_engine import DEFAULT_SIMILARITY_THRESHOLD, MixtureEngine  # noqa: E402
from core.physiology import PHYSIOLOGICAL_STATES  # noqa: E402


def _load_selected_preset() -> None:
    preset_name = st.session_state.get("selected_preset", DEFAULT_PRESET_NAME)
    st.session_state["smiles_input"] = PRESET_EXAMPLES[preset_name]["input_text"]


def _render_legend_html() -> str:
    chips = "".join(
        f'<span style="display:inline-flex;align-items:center;gap:5px;font-size:12px;'
        f'color:#334155;margin-right:10px;">'
        f'<span style="width:12px;height:12px;border-radius:3px;display:inline-block;'
        f'background:{fill};border:1.5px solid {stroke};"></span>{label}</span>'
        for label, fill, stroke in RISK_LEGEND
    )
    return (
        '<div style="display:flex;flex-wrap:wrap;justify-content:center;padding:8px 4px;'
        'border-top:1px solid #e2e8f0;margin-top:6px;">'
        f"{chips}</div>"
    )


def _build_trace_rows(
    organs: dict[str, Any],
    selected_organ_id: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    target_organs = (
        [organs[selected_organ_id]]
        if selected_organ_id != "ALL" and selected_organ_id in organs
        else sorted(organs.values(), key=lambda o: (-o["score"], o["organ_id"]))
    )

    for organ in target_organs:
        for c in organ["contributions"]:
            rows.append(
                {
                    "Organ": organ["label"],
                    "Compound(s)": " + ".join(c["compounds"]),
                    "Enzyme": c["enzyme"],
                    "UniProt": c["uniprot_id"],
                    "Rule": c["rule"],
                    "Mechanism": c["mechanism"],
                    "Matched Ligand": c["matched_ligand"],
                    "Affinity": round(float(c["affinity_score"]), 3),
                    "Tissue Weight": round(float(c["tissue_weight"]), 2),
                    "ADME Gate": c["adme_gate"],
                    "ADME Factor": round(float(c["adme_factor"]), 3),
                    "Contribution": round(float(c["contribution"]), 3),
                    "Data Status": c["data_status"],
                }
            )
    rows.sort(key=lambda r: (-r["Contribution"], r["Organ"], r["Enzyme"]))
    return rows


def main() -> None:
    st.set_page_config(
        page_title="ADMETify — Holistic Organ & Enzyme Risk Screening",
        layout="wide",
    )

    if "selected_preset" not in st.session_state:
        st.session_state["selected_preset"] = DEFAULT_PRESET_NAME
    if "smiles_input" not in st.session_state:
        st.session_state["smiles_input"] = PRESET_EXAMPLES[DEFAULT_PRESET_NAME]["input_text"]

    st.title("ADMETify — Holistic Chemical & Mixture Organ-Impact Screen")
    st.caption(
        "Auditable 3-layer MVP evaluating single compounds and chemical mixtures across a "
        "seed panel of human biotransformation and toxicity-target enzymes."
    )

    with st.sidebar:
        st.header("Input & Parameters")
        st.selectbox(
            "Example presets",
            options=list(PRESET_EXAMPLES.keys()),
            key="selected_preset",
        )
        st.caption(PRESET_EXAMPLES[st.session_state["selected_preset"]]["description"])
        st.button("Load Preset", on_click=_load_selected_preset, use_container_width=True)

        st.text_area(
            "Compounds (`Name, SMILES` or bare `SMILES`, one per line)",
            key="smiles_input",
            height=150,
            help="Enter one compound per line. Lines starting with # are ignored.",
        )

        similarity_threshold = st.slider(
            "Similarity Threshold (ECFP4 Tanimoto)",
            min_value=0.10,
            max_value=0.90,
            value=DEFAULT_SIMILARITY_THRESHOLD,
            step=0.05,
        )
        prefer_ml = st.checkbox(
            "Prefer admet-ai ML backend (if installed)",
            value=True,
            help="Automatically falls back to deterministic RDKit physicochemical rules if admet-ai is absent.",
        )
        use_qsar = st.checkbox(
            "Use trained ChEMBL QSAR classifiers",
            value=True,
            help="Replaces noisy 2D inhibitor Tanimoto matching with scaffold-validated scikit-learn models where available.",
        )
        simulate_metabolites = st.checkbox(
            "Simulate Phase I metabolites (RDKit rules)",
            value=True,
            help="Generates Phase I metabolites (ester hydrolysis, O/N-dealkylation, alcohol oxidation, P=S desulfuration) and scores them jointly.",
        )
        simulate_phase2 = st.checkbox(
            "Model Phase II conjugation balance",
            value=True,
            help="Applies UGT/SULT/NAT/GST conjugation detoxification balance and flags UGT1A1 impairment in mixtures.",
        )
        physiological_state = st.selectbox(
            "Physiological State",
            options=list(PHYSIOLOGICAL_STATES.keys()),
            format_func=lambda key: PHYSIOLOGICAL_STATES[key].label,
            help="Switches between healthy basal HPA+GTEx tissue weights and literature-grounded pathological states.",
        )
        st.caption(PHYSIOLOGICAL_STATES[physiological_state].description)

        use_ivive_dosing = st.checkbox(
            "Apply static IVIVE dose & route scaling",
            value=False,
            help="Scales systemic, portal-hepatic, and GI exposure from daily dose (mg) and route (oral vs IV).",
        )
        default_route = "oral"
        default_dose_mg: float | None = None
        if use_ivive_dosing:
            default_route = st.selectbox(
                "Administration Route",
                options=list(SUPPORTED_ROUTES),
                format_func=lambda r: "Oral (first-pass F + portal load)" if r == "oral" else "Intravenous (F = 1.0, bypasses GI bolus)",
            )
            default_dose_mg = float(
                st.number_input(
                    "Daily Dose (mg)",
                    min_value=0.1,
                    max_value=5000.0,
                    value=100.0,
                    step=10.0,
                )
            )

    entries = parse_smiles_text(st.session_state["smiles_input"])
    bridge = AdmetBridge(prefer_ml=prefer_ml)
    engine = MixtureEngine(
        admet_bridge=bridge,
        similarity_threshold=similarity_threshold,
        use_qsar=use_qsar,
        simulate_metabolites=simulate_metabolites,
        simulate_phase2=simulate_phase2,
        physiological_state=physiological_state,
    )
    evaluation = engine.evaluate(
        entries,
        strict=False,
        default_dose_mg=default_dose_mg,
        default_route=default_route,
    )

    qsar_label = (
        f"QSAR active ({evaluation['qsar_models_loaded']}/{len(engine.subgraph['enzymes'])} targets)"
        if evaluation["use_qsar"] and evaluation["qsar_models_loaded"] > 0
        else "Tanimoto baseline"
    )
    metab_label = (
        f"active ({evaluation['summary']['simulated_metabolite_count']} simulated)"
        if evaluation.get("simulate_metabolites")
        else "off"
    )
    state_info = evaluation["physiological_state"]
    if str(evaluation["data_status"]).startswith("chembl_hpa"):
        st.info(
            f"**Curated Provenance (`{evaluation['data_status']}`):** Enzyme inhibitors include "
            "experimental bioactivities from **ChEMBL** (`IC50/Ki`) with Platt-calibrated QSAR "
            "classifiers, and organ expression weights combine **The Human Protein Atlas** (IHC) "
            "and **GTEx** (RNA-seq median TPM across 54 tissues), paired with curated FDA "
            "clinical probe substrates/inducers. "
            f"Classifier mode: **`{qsar_label}`** | Phase I metabolism: **`{metab_label}`** | "
            f"Physiological state: **`{state_info['state_id']}`** | "
            f"ADMET backend: **`{evaluation['admet_backend']}`**."
        )
        if state_info["state_id"] != "healthy_basal":
            refs = "; ".join(state_info.get("literature_references", []))
            st.info(
                f"**Pathological State Active (`{state_info['label']}`):** "
                f"{state_info['description']} *References: {refs}.*"
            )
    else:
        st.warning(
            f"**Mock/Seed Data Notice (`{evaluation['data_status']}`):** Tissue specificity weights "
            "and reference ligands in `data/enzymes_subgraph.json` are unvalidated MVP seed "
            "placeholders. Validate or replace with **ChEMBL** and **The Human Protein Atlas** "
            f"before scientific or clinical use. Active ADMET backend: **`{evaluation['admet_backend']}`**."
        )

    if evaluation["invalid_inputs"]:
        bad_msgs = "; ".join(
            f"{item['name']} ({item['input_smiles']!r})" for item in evaluation["invalid_inputs"]
        )
        st.error(f"Invalid SMILES skipped: {bad_msgs}")

    if evaluation["out_of_domain_compounds"]:
        ood_lines = "\n".join(f"- {msg}" for msg in evaluation["applicability_domain_warnings"])
        st.error(
            "**Out-of-Domain Guardrail Triggered:** ADMETify evaluates organic small molecules only "
            "(elements `H, B, C, N, O, F, P, S, Cl, Br, I`, `>= 3` heavy atoms, `MW <= 1200 Da`) "
            "and refuses to score excluded compounds as safe:\n\n"
            f"{ood_lines}"
        )

    if evaluation.get("stereochemistry_warnings"):
        stereo_lines = "\n".join(f"- {msg}" for msg in evaluation["stereochemistry_warnings"])
        st.warning(
            "**Unassigned Stereocenter Audit:** One or more compounds contain undefined chiral "
            "centers (`?` instead of `@`/`@@`):\n\n"
            f"{stereo_lines}"
        )

    if evaluation.get("model_ad_warnings"):
        ad_lines = "\n".join(f"- {msg}" for msg in evaluation["model_ad_warnings"])
        st.warning(
            "**Chemical Novelty / Applicability Domain Audit:** One or more molecules sit near or "
            "outside the training domain or show ML toxicity discordance:\n\n"
            f"{ad_lines}"
        )

    if evaluation["compound_count"] == 0:
        st.info("Enter at least one valid SMILES string in the sidebar to run the evaluation.")
        return
    if evaluation["in_domain_count"] == 0:
        st.info("All provided compounds lie outside the organic small-molecule applicability domain.")
        return

    left_col, right_col = st.columns([1.05, 1.35], gap="large")

    with left_col:
        st.subheader("2D Anatomical Risk Map")
        svg_markup = render_body_map_svg(evaluation)
        card_html = (
            '<div style="background:#ffffff;border:1px solid #e2e8f0;border-radius:12px;'
            'padding:12px 12px 6px 12px;box-shadow:0 1px 3px rgba(15,23,42,0.06);">'
            f'<div style="max-width:360px;margin:0 auto;">{svg_markup}</div>'
            f"{_render_legend_html()}"
            "</div>"
        )
        components.html(card_html, height=645, scrolling=False)

        summary = evaluation["summary"]
        m1, m2 = st.columns(2)
        m1.metric("Highest-Risk Organ", summary["highest_risk_organ_label"])
        m2.metric("Max Organ Score", f"{summary['max_organ_score']:.2f}")
        m3, m4 = st.columns(2)
        m3.metric("Overall Alert", summary["overall_alert_level"].upper())
        m4.metric("Mixture Conflicts", str(summary["conflict_count"]))

    with right_col:
        if evaluation["summary"]["max_organ_score"] == 0.0:
            st.info(
                f"**Applicability Domain Notice:** No input compound matched the "
                f"{len(engine.subgraph['enzymes'])}-target safety and metabolism panel "
                "above the current ECFP4 Tanimoto threshold. A score of `0.00` means *no structural "
                "precedent in the current subgraph* — it is **not** proof of biological safety."
            )

        st.subheader("Mixture Interactions & DDI Alerts")
        interactions = evaluation["mixture_interactions"]
        if not evaluation["is_mixture"]:
            st.caption("Single-compound evaluation active. Add 2 or more SMILES to evaluate mixture interactions.")
        elif not interactions:
            st.success("No cross-compound biotransformation conflicts or convergent pathway alerts detected.")
        else:
            for item in interactions:
                if item["type"] == "biotransformation_conflict":
                    st.error(
                        f"**Biotransformation Conflict — {item['enzyme']} ({item['uniprot_id']})**\n\n"
                        f"{item['rationale']}\n\n"
                        f"- Inhibitor: `{item['inhibitor_compound']}` (sim {item['inhibitor_similarity']:.2f})\n"
                        f"- Substrate: `{item['substrate_compound']}` (sim {item['substrate_similarity']:.2f})\n"
                        f"- Affected organs: `{', '.join(item['affected_organs'])}`"
                    )
                elif item["type"] == "bioactivation_induction_synergy":
                    st.error(
                        f"**Bioactivation + Induction Synergy — {item['enzyme']} ({item['uniprot_id']})**\n\n"
                        f"{item['rationale']}\n\n"
                        f"- Inducer: `{item['inducer_compound']}` (sim {item['inducer_similarity']:.2f})\n"
                        f"- Bioactivated substrate: `{item['substrate_compound']}` (sim {item['substrate_similarity']:.2f})\n"
                        f"- Alerts: `{', '.join(item['bioactivation_alert_ids'])}`\n"
                        f"- Affected organs: `{', '.join(item['affected_organs'])}`"
                    )
                elif item["type"] == "metabolite_bioactivation_induction_synergy":
                    st.error(
                        f"**Metabolite Bioactivation + Induction Synergy — {item['enzyme']} ({item['uniprot_id']})**\n\n"
                        f"{item['rationale']}\n\n"
                        f"- Inducer: `{item['inducer_compound']}` (sim {item['inducer_similarity']:.2f})\n"
                        f"- Parent / Metabolite: `{item['substrate_compound']}` -> `{item['metabolite_name']}` (p={item['formation_probability']:.2f})\n"
                        f"- Alerts: `{', '.join(item['bioactivation_alert_ids'])}`\n"
                        f"- Affected organs: `{', '.join(item['affected_organs'])}`"
                    )
                elif item["type"] == "metabolite_biotransformation_conflict":
                    st.error(
                        f"**Metabolite Biotransformation Conflict — {item['enzyme']} ({item['uniprot_id']})**\n\n"
                        f"{item['rationale']}\n\n"
                        f"- Metabolite: `{item['metabolite_name']}` (p={item['formation_probability']:.2f})\n"
                        f"- Affected organs: `{', '.join(item['affected_organs'])}`"
                    )
                elif item["type"] == "phase2_conjugation_impairment":
                    st.error(
                        f"**Phase II Conjugation Impairment — {item['enzyme']} ({item['uniprot_id']})**\n\n"
                        f"{item['rationale']}\n\n"
                        f"- Inhibitor: `{item['inhibitor_compound']}` (sim {item['inhibitor_similarity']:.2f})\n"
                        f"- Affected alerts: `{', '.join(item['bioactivation_alert_ids'])}`\n"
                        f"- Affected organs: `{', '.join(item['affected_organs'])}`"
                    )
                elif item["type"] == "metabolite_shared_pathway_accumulation":
                    st.warning(
                        f"**Metabolite Shared-Pathway Accumulation — {item['enzyme']} ({item['uniprot_id']})**\n\n"
                        f"{item['rationale']} "
                        f"Affected organs: `{', '.join(item['affected_organs'])}`."
                    )
                elif item["type"] == "metabolic_induction_clearance":
                    st.warning(
                        f"**Metabolic Induction Shift — {item['enzyme']} ({item['uniprot_id']})**\n\n"
                        f"{item['rationale']} "
                        f"Affected organs: `{', '.join(item['affected_organs'])}`."
                    )
                else:
                    st.warning(
                        f"**Shared-Pathway Accumulation — {item['enzyme']} ({item['uniprot_id']})**\n\n"
                        f"{item['rationale']} "
                        f"Affected organs: `{', '.join(item['affected_organs'])}`."
                    )

        st.subheader("Organ Risk Breakdown")
        organ_rows = [
            {
                "Organ": data["label"],
                "Organ ID": oid,
                "System": data["physiological_system"],
                "ADME Gate": data["adme_gate"],
                "Score": round(float(data["score"]), 4),
                "Alert": data["alert_level"].upper(),
                "Contributions": data["contribution_count"],
            }
            for oid, data in sorted(
                evaluation["organs"].items(),
                key=lambda kv: (-kv[1]["score"], kv[0]),
            )
        ]
        st.dataframe(organ_rows, use_container_width=True, hide_index=True)

        if evaluation.get("dosing_applied"):
            st.subheader("Static IVIVE Exposure Scaling")
            ivive_rows = []
            for cmpd in evaluation["compounds"]:
                exp = cmpd["ivive_exposure"]
                ivive_rows.append(
                    {
                        "Compound": cmpd["name"],
                        "Route": str(exp["route"]).upper(),
                        "Dose (mg)": exp["dose_mg"],
                        "F": exp["oral_bioavailability_f"],
                        "fu,p": exp["fraction_unbound_plasma"],
                        "Vdss (L)": exp["vdss_l"],
                        "Cmax,u (uM)": exp["systemic_cmax_unbound_uM"],
                        "I_in,max,u (uM)": exp["hepatic_portal_inlet_uM"],
                        "Systemic Scale": exp["organ_scales"]["systemic"],
                        "Hepatic Scale": exp["organ_scales"]["hepatic"],
                        "GI Scale": exp["organ_scales"]["gi"],
                    }
                )
            st.dataframe(ivive_rows, use_container_width=True, hide_index=True)

        st.subheader("Traceability Explorer")
        organ_options = ["ALL"] + list(evaluation["organs"].keys())
        selected_organ = st.selectbox(
            "Filter trace by organ",
            options=organ_options,
            format_func=lambda oid: (
                "All organs" if oid == "ALL" else f"{evaluation['organs'][oid]['label']} ({oid})"
            ),
        )
        trace_rows = _build_trace_rows(evaluation["organs"], selected_organ)
        if trace_rows:
            st.dataframe(trace_rows, use_container_width=True, hide_index=True)
        else:
            st.caption("No enzyme-level contributions exceeded the similarity threshold for this selection.")

        with st.expander("Simulated Phase I Metabolites"):
            mets = evaluation.get("metabolites", [])
            if mets:
                met_rows = [
                    {
                        "Parent": m["parent_name"],
                        "Rule": m["rule_id"],
                        "Enzymes": ", ".join(m["primary_enzymes"]),
                        "Prob.": round(float(m["formation_probability"]), 2),
                        "Metabolite SMILES": m["canonical_smiles"],
                        "New Bioactivation Alerts": ", ".join(m.get("new_bioactivation_alert_ids", [])) or "None",
                        "Novel Enzyme Activations": ", ".join(m.get("novel_enzyme_activations", [])) or "None",
                        "Phase II Detoxification": (
                            f"-{round(100 * float(m.get('phase2_conjugation', {}).get('capped_detoxification_capacity', 0.0)))}% "
                            f"({', '.join(m.get('phase2_conjugation', {}).get('primary_enzymes', [])) or 'None'})"
                        ),
                    }
                    for m in mets
                ]
                st.dataframe(met_rows, use_container_width=True, hide_index=True)
            else:
                st.caption("No Phase I metabolites generated for the current input/settings.")

        with st.expander("Compound ADME & Physicochemical Descriptors"):
            comp_rows = [
                {
                    "Compound": cmpd["name"],
                    "Canonical SMILES": cmpd["canonical_smiles"],
                    "Backend": cmpd["admet"]["backend"],
                    "MW": cmpd["descriptors"]["mw"],
                    "LogP": cmpd["descriptors"]["logp"],
                    "TPSA": cmpd["descriptors"]["tpsa"],
                    "BBB Access": cmpd["admet"]["access_factors"]["bbb_permeability"],
                    "Hepatic Access": cmpd["admet"]["access_factors"]["hepatic_access"],
                    "GI Access": cmpd["admet"]["access_factors"]["gi_access"],
                    "Bioactivation Alerts": len(cmpd["bioactivation_alerts"]),
                    "MedChem Alerts (Brenk/PAINS/NIH)": ", ".join(
                        f"{a['catalog'].upper()}:{a['description']}"
                        for a in cmpd.get("medicinal_chemistry_alerts", [])
                    ) or "None",
                    "AD Tier (maxSim)": (
                        f"{cmpd.get('model_ad_summary', {}).get('overall_tier', 'N/A')} "
                        f"({cmpd.get('model_ad_summary', {}).get('max_tanimoto_across_panel', 0.0):.2f})"
                    ),
                    "Phase II Pathways": ", ".join(
                        cmpd.get("phase2_conjugation", {}).get("matched_rule_ids", [])
                    ) or "None",
                    "Hep Risk (heur.)": cmpd["admet"]["hepatotoxicity_risk"],
                }
                for cmpd in evaluation["compounds"]
            ]
            st.dataframe(comp_rows, use_container_width=True, hide_index=True)

        with st.expander("3D Conformer Geometry & Stereochemistry Audit"):
            geom_rows = []
            for cmpd in evaluation["compounds"]:
                stereo = cmpd.get("stereochemistry", {})
                shape = compute_3d_shape_descriptors(cmpd["canonical_smiles"])
                geom_rows.append(
                    {
                        "Compound": cmpd["name"],
                        "Chiral Centers": stereo.get("chiral_centers_total", 0),
                        "Unassigned": stereo.get("unassigned_centers", 0),
                        "Configurations": ", ".join(stereo.get("configurations", [])) or "Achiral",
                        "Fsp3": cmpd["descriptors"].get("fraction_csp3", 0.0),
                        "Shape Class": shape.get("shape_class", shape.get("status", "N/A")),
                        "NPR1": shape.get("npr1"),
                        "NPR2": shape.get("npr2"),
                        "PBF": shape.get("pbf"),
                        "Rg (A)": shape.get("radius_of_gyration"),
                    }
                )
            st.dataframe(geom_rows, use_container_width=True, hide_index=True)
            st.caption(
                "Chirality-aware ECFP4 distinguishes (R)/(S) stereoisomers when ChEMBL training data "
                "contains stereochemical pairs; receptor-level 3D enantioselectivity (e.g., (S)- vs. "
                "(R)-thalidomide binding to cereblon) requires 3D protein-ligand docking (e.g., AutoDock Vina)."
            )

        st.download_button(
            label="Download Traceable JSON Report",
            data=json.dumps(evaluation, indent=2),
            file_name="admetify_evaluation_report.json",
            mime="application/json",
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
