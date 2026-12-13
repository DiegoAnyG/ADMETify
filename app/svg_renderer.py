"""Dynamic SVG body-map renderer backed by Python's standard XML library."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

SVG_NAMESPACE = "http://www.w3.org/2000/svg"
DEFAULT_SVG_PATH = Path(__file__).resolve().parent.parent / "assets" / "body_map.svg"

RISK_LEGEND: tuple[tuple[str, str, str], ...] = (
    ("No Hit (0.00)", "#cbd5e1", "#64748b"),
    ("Low (<0.25)", "#6ee7b7", "#047857"),
    ("Moderate (0.25-0.49)", "#fbbf24", "#b45309"),
    ("High (0.50-0.74)", "#f97316", "#c2410c"),
    ("Critical (>=0.75)", "#ef4444", "#991b1b"),
)


def score_to_colors(score: float) -> tuple[str, str]:
    """Map a bounded [0.0, 1.0] organ risk score to (fill_hex, stroke_hex)."""
    value = max(0.0, min(1.0, float(score)))
    if value <= 0.0:
        return "#cbd5e1", "#64748b"
    if value < 0.25:
        return "#6ee7b7", "#047857"
    if value < 0.50:
        return "#fbbf24", "#b45309"
    if value < 0.75:
        return "#f97316", "#c2410c"
    return "#ef4444", "#991b1b"


def _local_tag(element: ET.Element) -> str:
    tag = element.tag
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def _build_tooltip(organ_data: dict[str, Any]) -> str:
    label = str(organ_data.get("label", organ_data.get("organ_id", "Organ")))
    score = float(organ_data.get("score", 0.0))
    alert = str(organ_data.get("alert_level", "low"))
    contribs = organ_data.get("contributions", [])
    if not contribs:
        return f"{label}: {score:.2f} ({alert}) — no enzyme hits above threshold"

    top_parts = [
        f"{c['enzyme']} ({c['mechanism']}: {float(c['contribution']):.2f})"
        for c in contribs[:3]
    ]
    return f"{label}: {score:.2f} ({alert}) | Top: " + "; ".join(top_parts)


def render_body_map_svg(
    evaluation: dict[str, Any],
    svg_path: Path | str | None = None,
) -> str:
    """Color identifiable organ groups in body_map.svg from MixtureEngine output."""
    ET.register_namespace("", SVG_NAMESPACE)
    target = Path(svg_path) if svg_path is not None else DEFAULT_SVG_PATH
    tree = ET.parse(target)
    root = tree.getroot()

    by_id: dict[str, ET.Element] = {}
    for elem in root.iter():
        elem_id = elem.attrib.get("id")
        if elem_id:
            by_id[elem_id] = elem

    for organ_id, organ_data in evaluation.get("organs", {}).items():
        group = by_id.get(organ_id)
        if group is None:
            # Organs added in future whole-body datasets skip gracefully if absent in SVG.
            continue

        score = float(organ_data.get("score", 0.0))
        fill_hex, stroke_hex = score_to_colors(score)

        for descendant in group.iter():
            classes = descendant.attrib.get("class", "").split()
            if "organ-shape" in classes:
                descendant.set("fill", fill_hex)
                descendant.set("stroke", stroke_hex)
                descendant.set("fill-opacity", "0.90")

        title_elem = next((child for child in group if _local_tag(child) == "title"), None)
        if title_elem is None:
            title_elem = ET.Element(f"{{{SVG_NAMESPACE}}}title")
            group.insert(0, title_elem)
        title_elem.text = _build_tooltip(organ_data)

        score_badge = by_id.get(f"score-{organ_id}")
        if score_badge is not None:
            score_badge.text = f"{score:.2f}"
            score_badge.set("fill", "#0f172a" if score <= 0.0 else stroke_hex)

    return ET.tostring(root, encoding="unicode")
