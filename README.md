# ADMETify

An open-source, auditable prototype for holistic multi-organ hazard screening of **organic small-molecule compounds and mixtures** across key human enzymes, backed by **ChEMBL**, hybrid **Human Protein Atlas (IHC) + GTEx Portal (RNA TPM)** tissue expression, lightweight scaffold-validated & Platt-calibrated **scikit-learn QSAR classifiers**, and a 2D SVG anatomical risk map.

> [!IMPORTANT]
> **Applicability Domain & Provenance:** ADMETify scopes to **organic small molecules** (`H, B, C, N, O, F, P, S, Cl, Br, I`, `>= 3` heavy atoms, `MW <= 1200 Da`) and explicitly rejects organometallics and inorganic complexes (e.g., dimethylmercury, cisplatin). Enzyme inhibitors combine curated **ChEMBL** records (paginated `IC50/Ki pChEMBL >= 6.0` actives—or `>= 5.5` for sparse targets—and `>= 30 uM` inactives) with **Platt-calibrated `scikit-learn` QSAR classifiers** gated by a dual **OECD Principle 3** Model Applicability Domain (`max_train_tanimoto >= 0.20` AND physicochemical descriptor bounding box on `mw`, `logp`, `tpsa`, `heavy_atoms`) and stereoisomer-free (`isomericSmiles=False`) zero-leakage filtering. Organ expression combines **Human Protein Atlas** IHC profiles with **GTEx Portal** median RNA-seq TPM (`10/12` hybrid IHC+RNA, `2/12` GTEx RNA where HPA IHC is absent, `0/12` manual fallbacks). Please review the licensing notices in [`.licenses/`](.licenses/).

## Architecture (3 Layers)

1. **Data, Models & Curation Scripts (`data/`, `models/`, `scripts/`)**
   - `data/enzymes_subgraph.json`: Data-driven definition of target organs, ADME access gates, and 12 critical human enzymes (`CYP3A4`, `CYP2D6`, `CYP2C9`, `CYP1A2`, `CYP2C19`, `CYP2E1`, `UGT1A1`, `AChE`, `COX-1`, `COX-2`, `MAO-A`, `ACE`) with hybrid HPA IHC + GTEx median RNA TPM organ weights (`0/12` manual fallbacks).
   - `models/qsar_inhibitors.joblib` & `models/qsar_metrics.json`: Per-enzyme Platt-calibrated `scikit-learn` classifiers (`CalibratedClassifierCV(method="sigmoid", cv=3)` over L2 `LogisticRegression` or balanced `RandomForestClassifier`) trained on non-benchmark ChEMBL actives + inactives for **11/12** qualifying enzymes (`CYP2E1` trained with `pChEMBL >= 5.5` fallback; `UGT1A1` skipped at 12 actives / 21 inactives; mean 5-fold Bemis-Murcko scaffold CV ROC-AUC `0.8821`, mean Brier score `0.1369`, bundle `5.25 MB`).
   - `scripts/curate_from_caches.py` & `scripts/train_qsar_models.py`: Reproducible curation and QSAR training pipelines enforcing stereoisomer-free (`isomericSmiles=False`) zero overlap with out-of-sample benchmarks.
2. **Cheminformatics, Bioactivation, QSAR & Mixture Engine (`core/`)**
   - `core/chemistry.py`: RDKit SMILES validation, salt stripping, neutralization, cached Morgan fingerprints (ECFP4, radius 2, 2048 bits), formal/permanent-charge descriptors, and organic Applicability Domain checks.
   - `core/qsar.py`: 2056-dim ECFP4+descriptor featurization, Murcko scaffold `GroupKFold` evaluation, Platt sigmoid calibration with Brier scoring, and dual OECD Principle 3 Model Applicability Domain gating (`max_train_tanimoto >= 0.20` AND physicochemical descriptor bounding box on `mw`, `logp`, `tpsa`, `heavy_atoms`).
   - `core/admet_bridge.py`: Modular interface for optional `admet-ai` inference (`ADMETIFY_ADMET_PYTHON`) with a deterministic RDKit physicochemical fallback (including permanent-charge BBB exclusion).
   - `core/bioactivation.py`: 11 literature-curated RDKit SMARTS rules detecting reactive-metabolite precursors and direct electrophiles.
   - `core/metabolism.py`: 12 literature-curated RDKit reaction SMARTS rules for human Phase I biotransformation (ester/amide hydrolysis, oxidative desulfuration, primary alcohol oxidation, aromatic O-dealkylation, secondary/tertiary N-dealkylation, para-aminophenol quinoneimine oxidation, S-oxidation to sulfoxide/sulfone, aryl nitro reduction, and alkene epoxidation), with polyol/OOD guardrails and optional 2-generation cascades.
   - `core/mixture_engine.py`: Deterministic, order-independent rule engine computing bounded per-organ risk scores `[0.0, 1.0]`, joint parent + Phase I metabolite scoring (with formation-probability weighting and ADME gates), inhibitor+substrate conflicts, CYP induction and bioactivation-induction synergy alerts, shared-pathway accumulation, and full JSON traceability.
3. **2D Visualization Layer (`assets/` & `app/`)**
   - `assets/body_map.svg`, `app/svg_renderer.py`, `app/presets.py`, `app/streamlit_app.py`: Dynamic 2D anatomical SVG renderer and Streamlit UI with QSAR toggle, Phase I metabolism toggle & metabolite breakdown expander, presets, traceability explorer, and JSON export.

## Installation

```bash
pip install -r requirements.txt
```

Optional ML ADMET backend (recommended in an isolated environment):

```bash
pip install -r requirements-admet.txt
export ADMETIFY_ADMET_PYTHON=/path/to/admet-env/bin/python
```

## Running the Web App, Tests & Benchmarks

```bash
streamlit run app/streamlit_app.py
pytest -v
python benchmarks/run_benchmarks.py
python benchmarks/calibrate_threshold.py
```

### Out-of-Sample Benchmark Summary (QSAR vs. Tanimoto Baseline)

| Metric | Tanimoto Baseline (`use_qsar=False`) | QSAR + Dual Model AD (`use_qsar=True`) |
|---|---:|---:|
| ChEMBL Confirmed Inactives Specificity (`>= 50 uM`, n=20) | `55.0%` | **`95.0%` (+40.0%)** |
| Benign Negative Controls Specificity (n=5) | `100.0%` | `100.0%` |
| Clinical Single-Positive Sensitivity (n=9) | `100.0%` | **`100.0%`** (Top-2 organ accuracy `88.9%`) |
| Mixture DDI / Induction Detection Rate (n=4) | `100.0%` | `100.0%` |
| Organometallic Out-of-Domain Rejection (n=3) | `100.0%` | `100.0%` |
| Phase I Metabolism Activation / Bioactivation (n=5) | `20.0%` (`simulate_metabolites=False`) | **`100.0%` (`+80.0%` ablation gain)** |
