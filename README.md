# Anthrax

An open-source, auditable Minimum Viable Prototype (MVP) for holistic multi-organ hazard screening of **organic small-molecule compounds and mixtures** across key human enzymes, paired with a 2D SVG anatomical risk map and an out-of-sample benchmark suite.

> [!IMPORTANT]
> **Applicability Domain & Mock/Seed Data Notice:** Anthrax scopes to **organic small molecules** (`H, B, C, N, O, F, P, S, Cl, Br, I`, `>= 3` heavy atoms, `MW <= 1200 Da`) and explicitly rejects organometallics and inorganic complexes (e.g., dimethylmercury, cisplatin) instead of misclassifying them as safe. Tissue specificity weights and reference ligands bundled in [`data/enzymes_subgraph.json`](data/enzymes_subgraph.json) are explicitly tagged as `mock_seed` placeholders pending validation against **ChEMBL** and **The Human Protein Atlas**.

## Architecture (3 Layers)

1. **Data & Metabolic Subgraph (`data/`)**
   - `data/enzymes_subgraph.json`: Data-driven definition of target organs, ADME access gates, and a seed panel of 12 critical human enzymes (`CYP3A4`, `CYP2D6`, `CYP2C9`, `CYP1A2`, `CYP2C19`, `CYP2E1`, `UGT1A1`, `AChE`, `COX-1`, `COX-2`, `MAO-A`, `ACE`) with inhibitor, substrate, and inducer reference ligands.
2. **Cheminformatics, Bioactivation & Mixture Engine (`core/`)**
   - `core/chemistry.py`: RDKit SMILES validation, salt stripping and neutralization, canonical SMILES, Morgan fingerprints (ECFP4, radius 2, 2048 bits), formal/permanent-charge descriptors, organic Applicability Domain check, and Tanimoto similarity matching.
   - `core/admet_bridge.py`: Modular interface for optional local `admet-ai` inference (`ANTHRAX_ADMET_PYTHON` or direct import) with a deterministic RDKit physicochemical fallback (including permanent-charge BBB exclusion).
   - `core/bioactivation.py`: 11 literature-curated RDKit SMARTS rules detecting reactive-metabolite precursors and direct electrophiles (e.g., para-aminophenol/NAPQI, hydrazides, furans, reactive aldehydes).
   - `core/mixture_engine.py`: Deterministic, order-independent rule engine computing bounded per-organ risk scores `[0.0, 1.0]`, biotransformation inhibitor+substrate conflicts, CYP induction and bioactivation-induction synergy alerts, shared-pathway accumulation, ADME gate ablation (`use_adme_gates`), and full JSON traceability.
3. **2D Visualization Layer (`assets/` & `app/`)**
   - `assets/body_map.svg`: Clean 2D human silhouette with identifiable organ groups (`organ-brain`, `organ-lungs`, `organ-heart`, `organ-liver`, `organ-kidney`, `organ-gi`) and dynamic score callouts.
   - `app/svg_renderer.py`, `app/presets.py`, `app/streamlit_app.py`: Dynamic XML/SVG renderer and lightweight Streamlit UI with presets (including bioactivation synergy and out-of-domain guardrail demos), organ traceability tables, and JSON export.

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

## Running Tests & Out-of-Sample Benchmarks

```bash
pytest -v
python benchmarks/run_benchmarks.py
```
