"""Tests for the reproducible `.ify` snapshot format and CLI round-tripping."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from core.admet_bridge import AdmetBridge
from core.cli import main as cli_main
from core.ify_format import (
    IFY_FORMAT_ID,
    IFY_SCHEMA_VERSION,
    build_ify_payload,
    compute_core_manifest_sha256,
    load_ify,
    save_ify,
)
from core.mixture_engine import ENGINE_VERSION, MixtureEngine


def test_ify_payload_roundtrip_and_manifest_checksum(tmp_path: Path) -> None:
    checksum1 = compute_core_manifest_sha256()
    checksum2 = compute_core_manifest_sha256()
    assert len(checksum1) == 64
    assert checksum1 == checksum2

    engine = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False))
    entries = [{"name": "Benzofuroxan", "smiles": "[O-][n+]1onc2ccccc21", "dose_mg": 120.0, "route": "oral"}]
    ev = engine.evaluate(entries, physiological_state="healthy_basal")
    payload = build_ify_payload(
        inputs=entries,
        evaluation=ev,
        mode="mixture",
        runtime="python_local",
        parameters={"physiological_state": "healthy_basal", "default_dose_mg": 120.0, "default_route": "oral"},
    )
    assert payload["format"] == IFY_FORMAT_ID
    assert payload["schema_version"] == IFY_SCHEMA_VERSION
    assert payload["engine_version"] == ENGINE_VERSION == "1.0.0"
    assert payload["manifest_sha256"] == checksum1

    out_path = tmp_path / "session.ify"
    save_ify(out_path, payload)
    loaded = load_ify(out_path)
    assert loaded == payload

    bad_path = tmp_path / "bad.ify"
    bad_path.write_text(json.dumps({"format": "wrong", "inputs": []}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_ify(bad_path)


def test_cli_ify_export_and_reproducible_replay(tmp_path: Path) -> None:
    ify_path = tmp_path / "valdecoxib.ify"
    replay_json = tmp_path / "replay.json"

    rc1 = cli_main(
        [
            "--smiles",
            "Valdecoxib:Cc1onc(-c2ccccc2)c1-c1ccc(S(N)(=O)=O)cc1",
            "--state",
            "acute_inflammation",
            "--dose",
            "20",
            "--route",
            "oral",
            "--no-ml",
            "--ify-out",
            str(ify_path),
            "--quiet",
        ]
    )
    assert rc1 == 0
    doc = load_ify(ify_path)
    assert doc["parameters"]["physiological_state"] == "acute_inflammation"
    assert doc["parameters"]["default_dose_mg"] == 20.0

    rc2 = cli_main(
        [
            "--input",
            str(ify_path),
            "--no-ml",
            "--json-out",
            str(replay_json),
            "--quiet",
        ]
    )
    assert rc2 == 0
    replayed = json.loads(replay_json.read_text(encoding="utf-8"))
    assert replayed["summary"] == doc["results"]["summary"]
    assert {k: v["score"] for k, v in replayed["organs"].items()} == {
        k: v["score"] for k, v in doc["results"]["organs"].items()
    }
