"""Unit tests for the 2D anatomical SVG body map, renderer, presets, and UI syntax."""

import ast
import xml.etree.ElementTree as ET
from pathlib import Path

from app.presets import PRESET_EXAMPLES, parse_smiles_text
from app.svg_renderer import DEFAULT_SVG_PATH, render_body_map_svg, score_to_colors
from core.admet_bridge import AdmetBridge
from core.mixture_engine import MixtureEngine

REQUIRED_ORGAN_IDS = (
    "organ-brain",
    "organ-lungs",
    "organ-heart",
    "organ-liver",
    "organ-kidney",
    "organ-gi",
)


def test_body_map_svg_contains_all_required_organ_groups():
    tree = ET.parse(DEFAULT_SVG_PATH)
    root = tree.getroot()
    by_id = {elem.attrib["id"]: elem for elem in root.iter() if "id" in elem.attrib}

    for organ_id in REQUIRED_ORGAN_IDS:
        assert organ_id in by_id, f"Missing organ group {organ_id!r}"
        group = by_id[organ_id]
        shapes = [
            child
            for child in group.iter()
            if "organ-shape" in child.attrib.get("class", "").split()
        ]
        assert len(shapes) >= 1, f"Organ group {organ_id!r} has no .organ-shape elements"
        assert f"score-{organ_id}" in by_id


def test_render_body_map_svg_colors_liver_and_updates_scores_without_ns0():
    engine = MixtureEngine(admet_bridge=AdmetBridge(prefer_ml=False))
    entries = parse_smiles_text(
        PRESET_EXAMPLES["CYP3A4 Mixture Conflict (Ketoconazole + Midazolam)"]["input_text"]
    )
    evaluation = engine.evaluate(entries)

    svg_text = render_body_map_svg(evaluation)
    assert "ns0:" not in svg_text

    root = ET.fromstring(svg_text)
    by_id = {elem.attrib["id"]: elem for elem in root.iter() if "id" in elem.attrib}

    liver_score = evaluation["organs"]["organ-liver"]["score"]
    expected_fill, expected_stroke = score_to_colors(liver_score)
    liver_shapes = [
        el
        for el in by_id["organ-liver"].iter()
        if "organ-shape" in el.attrib.get("class", "").split()
    ]
    assert liver_shapes[0].attrib["fill"] == expected_fill
    assert liver_shapes[0].attrib["stroke"] == expected_stroke
    assert by_id["score-organ-liver"].text == f"{liver_score:.2f}"

    brain_score = evaluation["organs"]["organ-brain"]["score"]
    expected_brain_fill, _ = score_to_colors(brain_score)
    brain_shapes = [
        el
        for el in by_id["organ-brain"].iter()
        if "organ-shape" in el.attrib.get("class", "").split()
    ]
    assert brain_shapes[0].attrib["fill"] == expected_brain_fill

    # Negative control renders unhit organs in neutral slate.
    neg_entries = parse_smiles_text(PRESET_EXAMPLES["Negative Control (D-Glucose)"]["input_text"])
    neg_svg = render_body_map_svg(engine.evaluate(neg_entries))
    neg_root = ET.fromstring(neg_svg)
    neg_by_id = {elem.attrib["id"]: elem for elem in neg_root.iter() if "id" in elem.attrib}
    neg_brain_shapes = [
        el
        for el in neg_by_id["organ-brain"].iter()
        if "organ-shape" in el.attrib.get("class", "").split()
    ]
    assert neg_brain_shapes[0].attrib["fill"] == "#cbd5e1"


def test_render_body_map_svg_ignores_future_unmapped_organs_gracefully():
    evaluation = {
        "organs": {
            "organ-liver": {
                "organ_id": "organ-liver",
                "label": "Liver",
                "score": 0.62,
                "alert_level": "high",
                "contributions": [],
            },
            "organ-pancreas": {
                "organ_id": "organ-pancreas",
                "label": "Pancreas",
                "score": 0.80,
                "alert_level": "critical",
                "contributions": [],
            },
        }
    }
    svg_text = render_body_map_svg(evaluation)
    root = ET.fromstring(svg_text)
    by_id = {elem.attrib["id"]: elem for elem in root.iter() if "id" in elem.attrib}
    assert by_id["score-organ-liver"].text == "0.62"


def test_parse_smiles_text_supports_named_tab_bare_and_comments():
    raw = """
    # Comment line

    Aspirin, CC(=O)Oc1ccccc1C(=O)O
    Caffeine\tCn1cnc2c1c(=O)n(C)c(=O)n2C
    CC(=O)Nc1ccc(O)cc1
    """
    parsed = parse_smiles_text(raw)
    assert parsed == [
        ("Aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
        ("Caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
        "CC(=O)Nc1ccc(O)cc1",
    ]


def test_streamlit_app_parses_cleanly():
    app_path = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"
    source = app_path.read_text(encoding="utf-8")
    ast.parse(source, filename=str(app_path))
