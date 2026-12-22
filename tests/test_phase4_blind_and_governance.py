"""Phase 4 verification: double-blind cohort integrity, external validation kit, governance & versioning."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tomllib
from pathlib import Path

from rdkit import DataStructs

from core.chemistry import standardize_smiles
from core.mixture_engine import ENGINE_VERSION
from core.qsar import QsarModelRegistry

ROOT = Path(__file__).resolve().parent.parent
EXPECTED_BLIND_TARGETS = ("CYP1A2", "CYP2C19", "CYP2C9", "CYP2D6", "CYP3A4", "hERG")


def test_blind_cohort_zero_overlap_and_balance() -> None:
    cohort_path = ROOT / "benchmarks" / "blind_head_to_head_cohort.json"
    assert cohort_path.exists(), "Missing frozen double-blind cohort JSON"
    cohort = json.loads(cohort_path.read_text(encoding="utf-8"))
    reg = QsarModelRegistry.load()
    assert reg is not None

    for target in EXPECTED_BLIND_TARGETS:
        assert target in cohort["targets"]
        tdata = cohort["targets"][target]
        records = tdata["records"]
        assert tdata["selected_pos_count"] >= 50
        assert tdata["selected_neg_count"] >= 50
        assert len(records) == tdata["selected_pos_count"] + tdata["selected_neg_count"]
        assert all(float(r["admetify_max_tanimoto"]) < 0.999 for r in records)

        # Live spot-check against QsarModelRegistry train fingerprints
        train_fps = reg._get_decoded_train_fps(target)
        for rec in records[:5] + records[-5:]:
            std = standardize_smiles(rec["canonical_smiles"])
            live_sim = max(DataStructs.BulkTanimotoSimilarity(std.fingerprint, train_fps))
            assert live_sim < 0.999, f"Leakage detected for {target} {rec['compound_id']}: sim={live_sim}"


def test_blind_head_to_head_report_and_portal_inputs() -> None:
    report_path = ROOT / "benchmarks" / "results" / "blind_head_to_head_report.json"
    assert report_path.exists(), "Missing blind head-to-head report JSON"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    reg = QsarModelRegistry.load()
    assert reg is not None

    assert report["blinding_criteria"]["n_bootstrap"] == 1000
    for target in EXPECTED_BLIND_TARGETS:
        d = report["targets"][target]
        adm = d["admetify"]
        ai = d["admet_ai"]
        pd_d = d["paired_delta"]
        expected_thr = round(float(reg.models[target].get("threshold", 0.50)), 4)
        assert adm["threshold"] == expected_thr
        assert ai["threshold"] == 0.50
        assert 0.0 <= adm["roc_auc"] <= 1.0
        assert 0.0 <= ai["roc_auc"] <= 1.0
        assert math.isfinite(adm["brier_score"]) and math.isfinite(ai["brier_score"])
        assert len(pd_d["delta_roc_auc_ci95"]) == 2
        assert pd_d["delta_roc_auc_ci95"][0] <= pd_d["delta_roc_auc_ci95"][1]

    portal_dir = ROOT / "benchmarks" / "blind_portal_inputs"
    for fname in (
        "blind_portal_60_swissadme.txt",
        "blind_portal_60_admetlab3.smi",
        "blind_portal_60_protox3.csv",
        "blind_portal_60_manifest.json",
        "README.md",
    ):
        p = portal_dir / fname
        assert p.exists() and p.stat().st_size > 0
    manifest = json.loads((portal_dir / "blind_portal_60_manifest.json").read_text(encoding="utf-8"))
    assert manifest["n_compounds"] == 60

    assert (ROOT / "benchmarks" / "results" / "blind_head_to_head_comparison.png").exists()
    assert (ROOT / "benchmarks" / "results" / "blind_head_to_head_comparison.svg").exists()


def test_external_validation_scorer_end_to_end(tmp_path: Path) -> None:
    csv_path = tmp_path / "synthetic_val.csv"
    csv_path.write_text(
        "\n".join(
            [
                "compound_id,smiles,target,experimental_label,experimental_ic50_uM,assay_type,source_lab",
                "S1,CCCCc1ccc(cc1)C(=O)Nc1ccccc1,CYP1A2,1,1.2,synth_assay,TEST_LAB",
                "S2,CC(C)CC(=O)NCCOCCO,CYP1A2,0,85.0,synth_assay,TEST_LAB",
                "S3,NOT_A_VALID_SMILES,CYP1A2,0,50.0,synth_assay,TEST_LAB",
                "S4,COc1ccc(CCNC(=O)c2ccc(F)cc2)cc1,hERG,1,0.8,patch_clamp,TEST_LAB",
                "S5,CC(=O)OCC(=O)O,hERG,0,120.0,patch_clamp,TEST_LAB",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_json = tmp_path / "ext_report.json"
    out_md = tmp_path / "ext_report.md"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "score_external_validation.py"),
            "--input",
            str(csv_path),
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
            "--min-n-ci",
            "10",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["engine_version"] == ENGINE_VERSION
    assert payload["summary"]["n_input_rows"] == 5
    assert payload["summary"]["n_skipped"] == 1
    assert payload["summary"]["n_scored"] == 4
    assert "CYP1A2" in payload["per_target"]
    assert "hERG" in payload["per_target"]
    assert out_md.exists() and "ADMETify External Prospective Validation Report" in out_md.read_text(encoding="utf-8")


def test_governance_files_zenodo_and_version_consistency() -> None:
    required_files = (
        "CONTRIBUTING.md",
        "SECURITY.md",
        "DATA_UPDATE_POLICY.md",
        "REPRODUCIBILITY.md",
        ".zenodo.json",
        "docs/EXTERNAL_VALIDATION_PROTOCOL.md",
        "docs/templates/external_validation_template.csv",
        ".github/ISSUE_TEMPLATE/bug_report.yml",
        ".github/ISSUE_TEMPLATE/feature_request.yml",
        ".github/ISSUE_TEMPLATE/model_report.yml",
        ".github/PULL_REQUEST_TEMPLATE.md",
    )
    for rel in required_files:
        p = ROOT / rel
        assert p.exists() and p.stat().st_size > 20, f"Missing or empty governance file: {rel}"

    zenodo = json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))
    assert zenodo["version"] == ENGINE_VERSION
    assert zenodo["license"] == "MIT"
    assert zenodo["creators"][0]["orcid"] == "0009-0001-7549-9673"

    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["version"] == ENGINE_VERSION

    citation_text = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert f'version: "{ENGINE_VERSION}"' in citation_text

    bundle = json.loads((ROOT / "web" / "public" / "data" / "admetify_bundle.json").read_text(encoding="utf-8"))
    assert bundle["engine_version"] == ENGINE_VERSION
