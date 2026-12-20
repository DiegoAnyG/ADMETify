# ADMETify (`v2.1.0`)

[![CI](https://github.com/DiegoAnyG/ADMETify/actions/workflows/ci.yml/badge.svg)](https://github.com/DiegoAnyG/ADMETify/actions/workflows/ci.yml)
[![Deploy Web](https://github.com/DiegoAnyG/ADMETify/actions/workflows/deploy-web.yml/badge.svg)](https://github.com/DiegoAnyG/ADMETify/actions/workflows/deploy-web.yml)
[![Live App](https://img.shields.io/badge/WebApp-ADMET.ify%20(WASM)-0f766e)](https://diegoanyg.github.io/ADMETify/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Open-source, deterministic, zero-upload multi-organ safety pharmacology, drug-drug interaction (DDI), Phase I/II bioactivation, and systemic toxicity screening platform across **35 human targets**. Executes with identical outputs in **Python CLI** and **client-side WebAssembly (`ADMET.ify`)** directly in your browser.

> Numbers in this README and [`MODEL_CARDS.md`](MODEL_CARDS.md) are generated directly from repository JSON artifacts via `python3 scripts/generate_docs.py` and verified automatically in CI (`--check`).

## Live Web App

- **Browser App (100% client-side, zero uploads):** https://diegoanyg.github.io/ADMETify/
- **Interactive 6-organ anatomical diagram:** Pixel-registered translucent human mannequin with dynamic sRGB severity tinting (`Brain`, `Lungs`, `Heart`, `Liver`, `Kidneys`, `GI Tract`) and live RCSB PDB 3D previews for the top perturbed targets.
- **Reproducible sessions:** SHA-256 stamped `.ify` JSON manifests round-trip identically between Python CLI and WebAssembly.

## Architecture Snapshot

| Component | Count / Scope | Source / Artifact |
|---|---|---|
| Safety Pharmacology Panel | **35 human targets** (15 core + 20 Bowes/CiPA) | `data/enzymes_subgraph.json` (HPA IHC + GTEx v8) |
| Layer A Binary Classifiers | **33/35 trained** (Platt-calibrated, mean AUC `0.9120`, MCC `0.6719`, ECE `0.1104`) | `models/qsar_inhibitors.joblib` (`8.20 MB`) |
| Layer A `pIC50` Regressors | **34 trained** (60,965 ChEMBL pairs; static IVIVE occupancy θ) | `models/qsar_pic50.joblib` |
| Layer B Systemic Toxicity (TDC) | **3 endpoints**: AMES (AUC `0.8232`), LD50 (ρ `0.6037`), ClinTox (AUC `0.7705`, MCC `0.2691`) | `models/layer_b_toxicity.joblib` |
| Mechanistic Rule Engines | **17 reactive SMARTS** · **12 Phase I** · **6 Phase II** · **4 physiological states** | `core/bioactivation.py`, `core/metabolism.py`, `core/physiology.py` |

See [`MODEL_CARDS.md`](MODEL_CARDS.md) for per-target metrics, data counts, weak-target warnings (`UGT1A1`, `MRP2`, `CYP2E1`, `5-HT2B`, `CYP2C19`, `MAO-A`, `BSEP`, `COX-1`), and applicability-domain boundaries.

## Benchmark Summary (from `benchmarks/results/`)

| Benchmark | Metric | Value | Source JSON |
|---|---|---:|---|
| 22 Clinical Drug Combinations (Safe vs. Contraindicated) | Dosed ROC-AUC | **`0.9583`** (no-dose `0.8472`) | `clinical_combinations_audit.json` |
| 22 Clinical Drug Combinations | Safe `CRITICAL` rate / Top-1 / Top-2 organ acc | **`0/8`** · `86.4%` / `90.9%` | `clinical_combinations_audit.json` |
| External FDA DDI Cohort (`n=60`) | ROC-AUC / PR-AUC / MCC | **`0.9656`** / `0.9673` / `0.8375` (`sens=0.967`, `spec=0.867`) | `external_benchmark_summary.json` |
| B3DB BBB Cohort (`n=7,752`, `rdkit_fallback`) | ROC-AUC / MCC | **`0.8247`** / `0.5977` | `external_benchmark_summary.json` |
| TDC Novel hERG (`n=554`) | ROC-AUC (`s_max >= 0.45`) | **`0.8585`** (PR-AUC `0.9499`, cov `33.9%`) | `ad_degradation_analysis.json` |
| TDC Novel P-gp (`n=1153`) | ROC-AUC (`s_max >= 0.45`) | **`0.8963`** (PR-AUC `0.9820`, cov `37.0%`) | `ad_degradation_analysis.json` |

> **Note on stored external JSON:** `external_benchmark_summary.json` records the snapshot saved by the last external benchmark run (`rdkit_fallback` B3DB backend). Re-running `python3 benchmarks/run_external_benchmarks.py` refreshes those numbers against the current model bundle.

## Quickstart (Python CLI)

```bash
pip install -e ".[dev]"
admetify --smiles "CC(=O)Nc1ccc(O)cc1" --dose 1000 --route oral --state healthy_basal
admetify --smiles "CCO" --ify-out ethanol_session.ify
```

Optional `admet-ai` 41-endpoint local bridge (isolated env recommended):

```bash
pip install -r requirements-admet.txt
```

## Full Reproducibility Pipeline

```bash
# 1. Curate targets & train zero-leakage models (106 benchmark SMILES purged)
python3 scripts/curate_from_caches.py
python3 scripts/curate_bowes_expansion.py
python3 scripts/train_qsar_models.py
python3 scripts/train_bowes_qsar.py
python3 scripts/train_pic50_models.py
python3 scripts/train_layer_b_models.py

# 2. Export WebAssembly binary bundle & build static browser app
python3 scripts/export_web_bundle.py
cd web && npm ci && npm run build && cd ..

# 3. Run benchmarks, regenerate docs, and verify test suite
python3 benchmarks/run_benchmarks.py
python3 benchmarks/run_combinations_benchmark.py
python3 benchmarks/run_external_benchmarks.py --ad-degradation
python3 scripts/generate_docs.py --check
pytest -q
```

## Documentation, Licensing & Citation

- **Per-target model cards & limitations:** [`MODEL_CARDS.md`](MODEL_CARDS.md)
- **Release history:** [`CHANGELOG.md`](CHANGELOG.md)
- **Citation metadata:** [`CITATION.cff`](CITATION.cff)
- **Software license:** [MIT License](LICENSE) (third-party data attributions in [`.licenses/`](.licenses/))
