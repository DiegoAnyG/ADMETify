"""Tests for the standalone headless ADMETify CLI (zero Streamlit dependency)."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

from core.cli import main as cli_main


def test_cli_does_not_import_streamlit() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, core.cli; assert 'streamlit' not in sys.modules, 'streamlit imported'",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0


def test_cli_mixture_json_svg_and_benzofuroxan_alerts(tmp_path: Path, capsys) -> None:
    json_out = tmp_path / "bfx.json"
    svg_out = tmp_path / "bfx.svg"
    rc = cli_main(
        [
            "--smiles",
            "Benzofuroxan:[O-][n+]1onc2ccccc21",
            "--dose",
            "100",
            "--route",
            "oral",
            "--no-ml",
            "--json-out",
            str(json_out),
            "--svg-out",
            str(svg_out),
        ]
    )
    assert rc == 0
    out_txt = capsys.readouterr().out
    assert "furoxan_benzofuroxan" in out_txt
    assert "borderline_extrapolation" in out_txt

    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["dosing_applied"] is True
    assert payload["compounds"][0]["model_ad_summary"]["overall_tier"] == "borderline_extrapolation"
    svg_text = svg_out.read_text(encoding="utf-8")
    assert "<svg" in svg_text and "organ-liver" in svg_text


def test_cli_batch_csv_with_per_row_dosing_and_state(tmp_path: Path) -> None:
    in_csv = tmp_path / "library.csv"
    in_csv.write_text(
        "name,smiles,dose_mg,route\n"
        "Valdecoxib,Cc1noc(-c2ccccc2)c1-c1ccc(S(N)(=O)=O)cc1,20,oral\n"
        "Acetaminophen_IV,CC(=O)Nc1ccc(O)cc1,500,iv\n",
        encoding="utf-8",
    )
    out_csv = tmp_path / "results.csv"
    out_json = tmp_path / "results.json"

    rc = cli_main(
        [
            "--input",
            str(in_csv),
            "--mode",
            "batch",
            "--state",
            "acute_inflammation",
            "--no-ml",
            "--csv-out",
            str(out_csv),
            "--json-out",
            str(out_json),
            "--quiet",
        ]
    )
    assert rc == 0

    with out_csv.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert rows[0]["label"] == "Valdecoxib"
    assert rows[0]["physiological_state"] == "acute_inflammation"
    assert rows[1]["label"] == "Acetaminophen_IV"
    assert rows[1]["route"] == "iv"
    assert float(rows[1]["cmax_unbound_uM"]) > 0.0

    batch_json = json.loads(out_json.read_text(encoding="utf-8"))
    assert batch_json["mode"] == "batch"
    assert batch_json["count"] == 2
