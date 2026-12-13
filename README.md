# Anthrax

An open-source, auditable Minimum Viable Prototype (MVP) for holistic multi-organ evaluation of single chemical compounds and chemical mixtures across key human enzymes, paired with a 2D SVG anatomical risk map.

> [!IMPORTANT]
> **Mock/Seed Data Notice:** All tissue specificity weights and reference ligands currently bundled in [`data/enzymes_subgraph.json`](data/enzymes_subgraph.json) are explicitly tagged as `mock_seed` placeholders for MVP testing. Validate or replace them with curated records from **ChEMBL** and **The Human Protein Atlas** before any scientific or regulatory use.

## Architecture (3 Layers)

1. **Data & Metabolic Subgraph (`data/`)**
   - `data/enzymes_subgraph.json`: Data-driven definition of target organs, ADME access gates, and a seed panel of 12 critical human enzymes (`CYP3A4`, `CYP2D6`, `CYP2C9`, `CYP1A2`, `CYP2C19`, `CYP2E1`, `UGT1A1`, `AChE`, `COX-1`, `COX-2`, `MAO-A`, `ACE`) designed for straightforward whole-body expansion.
2. **Cheminformatics & Mixture Engine (`core/`)**
   - `core/chemistry.py`: RDKit SMILES validation, salt stripping and neutralization, canonical SMILES, Morgan fingerprints (ECFP4, radius 2, 2048 bits), physicochemical descriptors, and Tanimoto similarity matching.
   - `core/admet_bridge.py`: Modular interface for optional local `admet-ai` inference (`ANTHRAX_ADMET_PYTHON` or direct import) with a deterministic RDKit physicochemical fallback.
   - `core/mixture_engine.py`: Deterministic, order-independent rule engine computing bounded per-organ risk scores `[0.0, 1.0]`, biotransformation conflict alerts (e.g., inhibitor + substrate on the same CYP isoform), shared-pathway accumulation, and full JSON traceability.
3. **2D Visualization Layer (`assets/` & `app/`)**
   - `assets/body_map.svg`: Clean 2D human silhouette with identifiable organ groups (`organ-brain`, `organ-lungs`, `organ-heart`, `organ-liver`, `organ-kidney`, `organ-gi`) and dynamic score callouts.
   - `app/svg_renderer.py`: Standard-library XML/SVG renderer coloring organs by risk tier and updating interactive hover tooltips.
   - `app/presets.py` & `app/streamlit_app.py`: Lightweight Streamlit UI with single/mixture SMILES input, curated demo presets, applicability-domain notice, organ traceability tables, and JSON export.

## Installation

```bash
pip install -r requirements.txt
```

Optional ML ADMET backend (recommended in an isolated environment):

```bash
pip install -r requirements-admet.txt
export ANTHRAX_ADMET_PYTHON=/path/to/admet-env/bin/python
```

## Running the Web App

```bash
streamlit run app/streamlit_app.py
```

## Running Tests

```bash
pytest -v
```
