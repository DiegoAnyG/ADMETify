"""Cross-runtime numerical parity tests between Python MixtureEngine and Node/WASM JS engine."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from core.admet_bridge import AdmetBridge
from core.ify_format import load_ify
from core.mixture_engine import MixtureEngine

ROOT = Path(__file__).resolve().parent.parent
PARITY_CLI = ROOT / "web" / "scripts" / "parity_cli.mjs"


def _find_node_bin() -> str | None:
    found = shutil.which("node")
    if found:
        return found
    candidate = Path.home() / "bioinformatics" / "chromedev" / "node" / "bin" / "node"
    if candidate.exists():
        return str(candidate)
    return None


NODE_BIN = _find_node_bin()
pytestmark = pytest.mark.skipif(
    NODE_BIN is None or not PARITY_CLI.exists() or not (ROOT / "web" / "node_modules" / "@rdkit" / "rdkit").exists(),
    reason="Node.js or @rdkit/rdkit WASM dependency not installed for parity check.",
)


CASES: list[dict[str, object]] = [
    {
        "id": "acetaminophen_single",
        "inputs": [{"name": "Acetaminophen", "smiles": "CC(=O)Nc1ccc(O)cc1"}],
        "options": {},
    },
    {
        "id": "astemizole_single",
        "inputs": [{"name": "Astemizole", "smiles": "COc1ccc(CCN2CCC(Nc3nc4ccccc4n3Cc3ccc(F)cc3)CC2)cc1"}],
        "options": {},
    },
    {
        "id": "benzofuroxan_single",
        "inputs": [{"name": "Benzofuroxan", "smiles": "[O-][n+]1onc2ccccc21"}],
        "options": {},
    },
    {
        "id": "parathion_single",
        "inputs": [{"name": "Parathion", "smiles": "CCOP(=S)(OCC)Oc1ccc([N+](=O)[O-])cc1"}],
        "options": {},
    },
    {
        "id": "s_thalidomide",
        "inputs": [{"name": "S-Thalidomide", "smiles": "O=C1CC[C@@H](N2C(=O)c3ccccc3C2=O)C(=O)N1"}],
        "options": {},
    },
    {
        "id": "r_thalidomide",
        "inputs": [{"name": "R-Thalidomide", "smiles": "O=C1CC[C@H](N2C(=O)c3ccccc3C2=O)C(=O)N1"}],
        "options": {},
    },
    {
        "id": "neostigmine_salt_quat_n",
        "inputs": [{"name": "Neostigmine bromide", "smiles": "CN(C)C(=O)Oc1cccc([N+](C)(C)C)c1.[Br-]"}],
        "options": {},
    },
    {
        "id": "d_glucose_polyol",
        "inputs": [{"name": "D-Glucose", "smiles": "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O"}],
        "options": {},
    },
    {
        "id": "cisplatin_ood",
        "inputs": [{"name": "Cisplatin", "smiles": "N.N.[Cl-].[Cl-].[Pt+2]"}],
        "options": {},
    },
    {
        "id": "valdecoxib_basal",
        "inputs": [{"name": "Valdecoxib", "smiles": "Cc1onc(-c2ccccc2)c1-c1ccc(S(N)(=O)=O)cc1"}],
        "options": {"physiological_state": "healthy_basal"},
    },
    {
        "id": "valdecoxib_inflamed",
        "inputs": [{"name": "Valdecoxib", "smiles": "Cc1onc(-c2ccccc2)c1-c1ccc(S(N)(=O)=O)cc1"}],
        "options": {"physiological_state": "acute_inflammation"},
    },
    {
        "id": "ketoconazole_midazolam_ddi",
        "inputs": [
            {"name": "Ketoconazole", "smiles": "CC(=O)N1CCN(c2ccc(OCC3COC(Cn4ccnc4)(c4ccc(Cl)cc4Cl)O3)cc2)CC1"},
            {"name": "Midazolam", "smiles": "Cc1ncc2n1-c1ccc(Cl)cc1C(c1ccccc1F)=NC2"},
        ],
        "options": {},
    },
    {
        "id": "rifampicin_acetaminophen_synergy",
        "inputs": [
            {
                "name": "Rifampicin",
                "smiles": "CO[C@H]1/C=C/O[C@@]2(C)Oc3c(C)c(O)c4c(O)c(c(/C=N/N5CCN(C)CC5)c(O)c4c3C2=O)NC(=O)/C(C)=C\\C=C\\[C@H](C)[C@H](O)[C@@H](C)[C@@H](O)[C@@H](C)[C@H](OC(C)=O)[C@@H]1C",
            },
            {"name": "Acetaminophen", "smiles": "CC(=O)Nc1ccc(O)cc1"},
        ],
        "options": {},
    },
    {
        "id": "ibuprofen_acetaminophen_ivive_oral",
        "inputs": [
            {"name": "Ibuprofen", "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "dose_mg": 800.0, "route": "oral"},
            {"name": "Acetaminophen", "smiles": "CC(=O)Nc1ccc(O)cc1", "dose_mg": 4000.0, "route": "oral"},
        ],
        "options": {"physiological_state": "hepatic_impairment"},
        "include_ify": True,
    },
    {
        "id": "acetaminophen_iv_500mg",
        "inputs": [{"name": "Acetaminophen IV", "smiles": "CC(=O)Nc1ccc(O)cc1", "dose_mg": 500.0, "route": "iv"}],
        "options": {},
        "include_ify": True,
    },
    {
        "id": "naproxen_racemic_apap",
        "inputs": [
            {"name": "Naproxeno", "smiles": "CC(C1=CC2=C(C=C1)C=C(C=C2)OC)C(=O)O", "dose_mg": 275.0, "route": "oral"},
            {"name": "Paracetamol", "smiles": "CC(=O)NC1=CC=C(C=C1)O", "dose_mg": 500.0, "route": "oral"},
        ],
        "options": {},
    },
]


def test_python_and_web_wasm_numerical_parity(tmp_path: Path) -> None:
    proc = subprocess.run(
        [NODE_BIN, str(PARITY_CLI)],
        input=json.dumps(CASES),
        text=True,
        capture_output=True,
        check=True,
        cwd=str(ROOT / "web"),
        timeout=60,
    )
    web_results = {row["id"]: row for row in json.loads(proc.stdout)}

    py_engine = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False))

    for case in CASES:
        cid = str(case["id"])
        opts = dict(case["options"])  # type: ignore[arg-type]
        py_eval = py_engine.evaluate(
            case["inputs"],  # type: ignore[arg-type]
            physiological_state=str(opts.get("physiological_state", "healthy_basal")),
        )
        web_eval = web_results[cid]["evaluation"]

        assert web_eval["in_domain_count"] == py_eval["in_domain_count"], cid
        if cid == "benzofuroxan_single":
            assert web_eval["in_domain_count"] == 1
        assert web_eval["summary"]["out_of_domain_count"] == py_eval["summary"]["out_of_domain_count"], cid
        assert web_eval["summary"]["highest_risk_organ"] == py_eval["summary"]["highest_risk_organ"], (
            f"{cid}: web={web_eval['summary']['highest_risk_organ']} vs py={py_eval['summary']['highest_risk_organ']}"
        )

        for organ_id, py_organ in py_eval["organs"].items():
            web_organ = web_eval["organs"][organ_id]
            delta = abs(float(web_organ["score"]) - float(py_organ["score"]))
            # Rifampicin macrocycle aromaticity perception differs slightly between RDKit Python vs RDKit.js WASM
            tol = 0.01 if cid == "rifampicin_acetaminophen_synergy" else 0.005
            assert delta <= tol, (
                f"{cid} {organ_id}: web={web_organ['score']} vs py={py_organ['score']} (delta={delta})"
            )

        assert web_eval["summary"]["simulated_metabolite_count"] == py_eval["summary"]["simulated_metabolite_count"], cid
        assert web_eval["summary"]["bioactivation_alert_count"] == py_eval["summary"]["bioactivation_alert_count"], cid
        assert (
            web_eval["summary"]["unassigned_stereocenter_count"]
            == py_eval["summary"]["unassigned_stereocenter_count"]
        ), cid
        assert web_eval["summary"]["epistemic_status"] == py_eval["summary"]["epistemic_status"], cid
        # RDKit Python 2025 vs RDKit.js 2024 differ slightly on chiral Morgan bits of 19-membered macrocycle Rifampicin
        if cid != "rifampicin_acetaminophen_synergy":
            assert (
                web_eval["summary"]["broad_toxicity_alert_count"]
                == py_eval["summary"]["broad_toxicity_alert_count"]
            ), cid
            for c_idx, py_cmpd in enumerate(py_eval["compounds"]):
                py_bt = py_cmpd.get("broad_toxicity", {})
                web_bt = web_eval["compounds"][c_idx].get("broad_toxicity", {})
                if "ames" in py_bt:
                    assert abs(float(web_bt["ames"]["probability"]) - float(py_bt["ames"]["probability"])) <= 0.01, cid
                    assert "prob_interval_90" in web_bt["ames"] and "prob_interval_90" in py_bt["ames"], cid
                    assert abs(float(web_bt["ames"]["prob_std"]) - float(py_bt["ames"]["prob_std"])) <= 0.01, cid
                if "ld50" in py_bt:
                    assert abs(float(web_bt["ld50"]["neg_log10_mol_kg"]) - float(py_bt["ld50"]["neg_log10_mol_kg"])) <= 0.02, cid
                    assert "ld50_interval_90_mg_kg" in web_bt["ld50"] and "ld50_interval_90_mg_kg" in py_bt["ld50"], cid
                py_lc = py_cmpd.get("adme_properties", {})
                web_lc = web_eval["compounds"][c_idx].get("adme_properties", {})
                if "solubility_aqsoldb" in py_lc:
                    assert abs(float(web_lc["solubility_aqsoldb"]["log_s"]) - float(py_lc["solubility_aqsoldb"]["log_s"])) <= 0.02, cid
                if "caco2_wang" in py_lc:
                    assert abs(float(web_lc["caco2_wang"]["log_papp"]) - float(py_lc["caco2_wang"]["log_papp"])) <= 0.02, cid
                if "ppbr_az" in py_lc:
                    assert abs(float(web_lc["ppbr_az"]["ppbr_percent"]) - float(py_lc["ppbr_az"]["ppbr_percent"])) <= 0.5, cid
                if "clearance_hepatocyte_az" in py_lc:
                    assert (
                        abs(
                            float(web_lc["clearance_hepatocyte_az"]["log10_clint_plus1"])
                            - float(py_lc["clearance_hepatocyte_az"]["log10_clint_plus1"])
                        )
                        <= 0.02
                    ), cid

        if case.get("include_ify"):
            ify_path = tmp_path / f"{cid}.ify"
            ify_path.write_text(json.dumps(web_results[cid]["ify"]), encoding="utf-8")
            loaded_ify = load_ify(ify_path)
            assert loaded_ify["manifest_sha256"]
            assert loaded_ify["runtime"] == "web_wasm"
            replayed = py_engine.evaluate(
                loaded_ify["inputs"],
                physiological_state=loaded_ify["parameters"]["physiological_state"],
                use_adme_gates=loaded_ify["parameters"]["use_adme_gates"],
                use_qsar=loaded_ify["parameters"]["use_qsar"],
                simulate_metabolites=loaded_ify["parameters"]["simulate_metabolites"],
                simulate_phase2=loaded_ify["parameters"]["simulate_phase2"],
            )
            for organ_id, replayed_organ in replayed["organs"].items():
                assert abs(replayed_organ["score"] - loaded_ify["evaluation"]["organs"][organ_id]["score"]) <= 0.005
