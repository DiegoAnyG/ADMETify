"""Portable, reproducible `.ify` session snapshot serialization for ADMETify."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

IFY_FORMAT_ID = "admetify.ify"
IFY_SCHEMA_VERSION = "1.0.0"

_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SUBGRAPH_PATH = _REPO_ROOT / "data" / "enzymes_subgraph.json"
DEFAULT_METRICS_PATH = _REPO_ROOT / "models" / "qsar_metrics.json"
DEFAULT_PIC50_METRICS_PATH = _REPO_ROOT / "models" / "qsar_pic50_metrics.json"
DEFAULT_LAYER_B_METRICS_PATH = _REPO_ROOT / "models" / "layer_b_metrics.json"


def compute_core_manifest_sha256(
    subgraph_path: Path | str | None = None,
    metrics_path: Path | str | None = None,
) -> str:
    """Compute a deterministic SHA-256 fingerprint of curated biological and QSAR artifacts."""
    sg_path = Path(subgraph_path) if subgraph_path is not None else DEFAULT_SUBGRAPH_PATH
    met_path = Path(metrics_path) if metrics_path is not None else DEFAULT_METRICS_PATH

    hasher = hashlib.sha256()
    for label, path in (
        ("subgraph", sg_path),
        ("qsar_metrics", met_path),
        ("pic50_metrics", DEFAULT_PIC50_METRICS_PATH),
        ("layer_b_metrics", DEFAULT_LAYER_B_METRICS_PATH),
    ):
        hasher.update(label.encode("utf-8"))
        hasher.update(b"\0")
        if path.exists():
            text = path.read_text(encoding="utf-8")
            hasher.update(text.replace("\r\n", "\n").encode("utf-8"))
        hasher.update(b"\0")
    return hasher.hexdigest()


def normalize_ify_inputs(
    entries: Sequence[str | tuple[str, str] | dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convert heterogeneous compound inputs into normalized `.ify` input dicts."""
    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(entries):
        if isinstance(item, tuple) and len(item) == 2:
            rec: dict[str, Any] = {
                "name": str(item[0]).strip() or f"Compound {idx + 1}",
                "smiles": str(item[1]).strip(),
            }
        elif isinstance(item, dict):
            smi = str(item.get("smiles", "")).strip()
            name = str(item.get("name") or smi or f"Compound {idx + 1}").strip()
            rec = {"name": name, "smiles": smi}
            if item.get("dose_mg") is not None:
                rec["dose_mg"] = float(item["dose_mg"])
            if item.get("route") is not None:
                rec["route"] = str(item["route"]).strip().lower()
        else:
            smi = str(item).strip()
            rec = {"name": f"Compound {idx + 1}", "smiles": smi}
        normalized.append(rec)
    return normalized


def build_ify_payload(
    inputs: Sequence[str | tuple[str, str] | dict[str, Any]],
    evaluation: dict[str, Any],
    *,
    mode: str = "mixture",
    runtime: str = "python_local",
    parameters: dict[str, Any] | None = None,
    manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Assemble a self-contained, reproducible `.ify` session payload."""
    engine_ver = str(evaluation.get("engine_version") or "1.0.0")
    checksum = manifest_sha256 or compute_core_manifest_sha256()
    clean_params = dict(parameters) if parameters is not None else {}
    return {
        "format": IFY_FORMAT_ID,
        "schema_version": IFY_SCHEMA_VERSION,
        "engine_version": engine_ver,
        "manifest_sha256": checksum,
        "runtime": runtime,
        "mode": mode,
        "parameters": clean_params,
        "inputs": normalize_ify_inputs(inputs),
        "results": evaluation,
    }


def save_ify(path: Path | str, payload: dict[str, Any]) -> Path:
    """Persist a `.ify` snapshot payload to disk as formatted UTF-8 JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return target


def load_ify(path: Path | str) -> dict[str, Any]:
    """Load and validate an ADMETify `.ify` snapshot file."""
    source = Path(path)
    data = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("format") != IFY_FORMAT_ID:
        raise ValueError(f"Invalid .ify snapshot format in {source}; expected {IFY_FORMAT_ID!r}.")
    inputs = data.get("inputs")
    if not isinstance(inputs, list) or not inputs:
        raise ValueError(f"Missing or empty 'inputs' list in .ify snapshot: {source}")
    for idx, item in enumerate(inputs):
        if not isinstance(item, dict) or not str(item.get("smiles", "")).strip():
            raise ValueError(f"Invalid compound entry at index {idx} in {source}.")
    return data
