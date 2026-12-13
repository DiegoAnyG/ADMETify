# Anthrax

An open-source, auditable prototype for holistic multi-organ hazard screening of **organic small-molecule compounds and mixtures** across key human enzymes, backed by **ChEMBL**, **The Human Protein Atlas**, lightweight scaffold-validated **scikit-learn QSAR classifiers**, and a 2D SVG anatomical risk map.

> [!IMPORTANT]
> **Applicability Domain & Provenance:** Anthrax scopes to **organic small molecules** (`H, B, C, N, O, F, P, S, Cl, Br, I`, `>= 3` heavy atoms, `MW <= 1200 Da`) and explicitly rejects organometallics and inorganic complexes (e.g., dimethylmercury, cisplatin). Enzyme inhibitors combine curated **ChEMBL** records (`IC50/Ki pChEMBL >= 6.0` actives and `>= 30 uM` inactives) with **scikit-learn** QSAR classifiers gated by an OECD Principle 3 Tanimoto applicability domain (`max_train_tanimoto >= 0.20`), while organ expression uses **The Human Protein Atlas** IHC profiles (with documented fallback where IHC staining is absent). Please review the licensing notices in [`.licenses/`](.licenses/).

## Architecture (3 Layers)

1. **Data, Models & Curation Scripts (`data/`, `models/`, `scripts/`)**
   - `data/enzymes_subgraph.json`: Data-driven definition of target organs, ADME access gates, and 12 critical human enzymes (`CYP3A4`, `CYP2D6`, `CYP2C9`, `CYP1A2`, `CYP2C19`, `CYP2E1`, `UGT1A1`, `AChE`, `COX-1`, `COX-2`, `MAO-A`, `ACE`).
   - `models/qsar_inhibitors.joblib` & `models/qsar_metrics.json`: Per-enzyme `scikit-learn` classifiers (`LogisticRegression` L2 or balanced `RandomForestClassifier`) trained on non-benchmark ChEMBL actives + inactives for 10/12 qualifying enzymes (mean 5-fold Bemis-Murcko scaffold CV ROC-AUC `0.8972`, bundle `1.35 MB`).
   - `scripts/curate_from_caches.py` & `scripts/train_qsar_models.py`: Reproducible curation and QSAR training pipelines enforcing zero overlap with out-of-sample benchmarks.
2. **Cheminformatics, Bioactivation, QSAR & Mixture Engine (`core/`)**
   - `core/chemistry.py`: RDKit SMILES validation, salt stripping, neutralization, cached Morgan fingerprints (ECFP4, radius 2, 2048 bits), formal/permanent-charge descriptors, and organic Applicability Domain checks.
   - `core/qsar.py`: 2056-dim ECFP4+descriptor featurization, Murcko scaffold `GroupKFold` evaluation, and OECD Principle 3 Tanimoto Model Applicability Domain gating (`DEFAULT_QSAR_AD_TANIMOTO = 0.20`).
   - `core/admet_bridge.py`: Modular interface for optional `admet-ai` inference (`ANTHRAX_ADMET_PYTHON`) with a deterministic RDKit physicochemical fallback (including permanent-charge BBB exclusion).
   - `core/bioactivation.py`: 11 literature-curated RDKit SMARTS rules detecting reactive-metabolite precursors and direct electrophiles.
   - `core/mixture_engine.py`: Deterministic, order-independent rule engine computing bounded per-organ risk scores `[0.0, 1.0]`, inhibitor+substrate conflicts, CYP induction and bioactivation-induction synergy alerts, shared-pathway accumulation, and full JSON traceability.
3. **2D Visualization Layer (`assets/` & `app/`)**
   - `assets/body_map.svg`, `app/svg_renderer.py`, `app/presets.py`, `app/streamlit_app.py`: Dynamic 2D anatomical SVG renderer and Streamlit UI with QSAR toggle, presets, traceability explorer, and JSON export.

## Installation

```bash
pip install -r requirements.txt
```

Optional ML ADMET backend (recommended in an isolated environment):

```bash
pip install -r requirements-admet.txt
export ANTHRAX_ADMET_PYTHON=/path/to/admet-env/bin/python
```

## Running the Web App, Tests & Benchmarks

```bash
streamlit run app/streamlit_app.py
pytest -v
python benchmarks/run_benchmarks.py
python benchmarks/calibrate_threshold.py
```

### Out-of-Sample Benchmark Summary (QSAR vs. Tanimoto Baseline)

| Metric | Tanimoto Baseline (`use_qsar=False`) | QSAR + Model AD (`use_qsar=True`) |
|---|---:|---:|
| ChEMBL Confirmed Inactives Specificity (`>= 50 uM`, n=20) | `55.0%` | **`85.0%` (+30.0%)** |
| Benign Negative Controls Specificity (n=5) | `100.0%` | `100.0%` |
| Clinical Single-Positive Sensitivity (n=9) | `100.0%` | `88.9%` |
| Mixture DDI / Induction Detection Rate (n=4) | `100.0%` | `100.0%` |
| Organometallic Out-of-Domain Rejection (n=3) | `100.0%` | `100.0%` |
