# ADMETify (`v2.2.0`)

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
| Layer A Binary Classifiers | **33/35 trained** (Platt-calibrated, mean AUC `0.9129`, MCC `0.6737`, ECE `0.1097`) | `models/qsar_inhibitors.joblib` (`7.25 MB`) |
| Layer A `pIC50` Regressors | **34 trained** (60,965 ChEMBL pairs; static IVIVE occupancy θ) | `models/qsar_pic50.joblib` |
| Layer B Systemic Toxicity (TDC) | **3 endpoints**: AMES (AUC `0.8232`), LD50 (ρ `0.6037`), ClinTox (AUC `0.7705`, MCC `0.2691`) | `models/layer_b_toxicity.joblib` |
| Mechanistic Rule Engines | **17 reactive SMARTS** · **12 Phase I** · **6 Phase II** · **4 physiological states** | `core/bioactivation.py`, `core/metabolism.py`, `core/physiology.py` |

See [`MODEL_CARDS.md`](MODEL_CARDS.md) for per-target metrics, data counts, weak-target warnings (`UGT1A1`, `MRP2`, `CYP2E1`, `5-HT2B`, `CYP2C19`, `MAO-A`, `BSEP`, `COX-1`), and applicability-domain boundaries.

## Benchmark Summary (Pre-Specified Thresholds & 95% Bootstrap CIs)

| Benchmark | Threshold Policy | Value [95% CI] | Source JSON |
|---|---|---|---|
| 22 Clinical Drug Combinations (Safe vs. Contraindicated) | Dosed score rank | AUC **`0.9583`** `[0.833, 1.000]` · `0/8` safe `CRITICAL` · Top-1 `90.9%` / Top-2 `90.9%` | `clinical_combinations_audit.json` |
| External FDA DDI Cohort (`n=60`) | A priori `≥ 0.01` | AUC **`0.9500`** `[0.883, 1.000]` · PR `0.9500` · MCC `0.9045` (`sens=0.900`, `spec=1.000`) | `external_benchmark_summary.json` |
| B3DB BBB Cohort (`n=7,752`, `rdkit_fallback`) | A priori `≥ 0.50` | AUC **`0.8247`** `[0.814, 0.835]` · PR `0.8454` · MCC `0.5733` | `external_benchmark_summary.json` |
| TDC DILI Liver (`n=467`, `rdkit_fallback`) | A priori `≥ 0.25` | AUC **`0.5667`** `[0.518, 0.619]` (Pfizer 3/75 `0.4286`) | `external_benchmark_summary.json` |
| TDC Novel hERG (`n=554`) | Train-CV (`s_max ≥ 0.45`) | AUC **`0.8585`** `[0.790, 0.921]` · PR `0.9499` · cov `33.9%` | `ad_degradation_analysis.json` |
| TDC Novel P-gp (`n=1153`) | Train-CV (`s_max ≥ 0.45`) | AUC **`0.8963`** `[0.854, 0.933]` · PR `0.9820` · cov `37.0%` | `ad_degradation_analysis.json` |

## Phase 2 Validation Highlights

- **Full nested 5×3 Bemis–Murcko scaffold CV (33 classifiers):** mean AUC **`0.9101`** (optimism delta vs. legacy OOF: `+0.0019`), MCC **`0.6590`**, Brier `0.1198`, ECE `0.1085`.
- **Chronological temporal split (24/33 evaluable targets, `90.5%` novel future scaffolds):** mean AUC **`0.7434`** (see [`MODEL_CARDS.md`](MODEL_CARDS.md) for asymmetric ChEMBL pagination caveat on `DAT`, `5-HT2A`, `MAO-A`, and low-N `CYP2E1`).
- **Left-censored Tobit L2 vs. anchored Ridge/RF (`pIC50 = 4.3`, 34 targets):** mean Harrell C-index **`0.7688`** (vs. Ridge `0.7639`, RF `0.7556`), temporal C-index **`0.6726`** (`n=27`), and censoring bound violations cut `88.2% → 65.7%`. Retained anchored `qsar_pic50.joblib` in production after A/B test (`0.9583` vs. `0.9444` 22-combo AUC).
- **Heuristic constant sensitivity:** 22-combo AUC remains `0.9583–0.9861` across `Km ∈ [250, 4000] mg`, `0.9583–0.9722` across `τ ∈ [0.00, 0.20]`, and `0.9583–0.9583` across `θ ∈ [0.00, 0.20]` (all `0/8` safe `CRITICAL`).
- **Artifacts:** [`models/phase2_validation_report.json`](models/phase2_validation_report.json) · [`benchmarks/results/sensitivity_analysis.json`](benchmarks/results/sensitivity_analysis.json) · [`benchmarks/results/per_target_calibration_curves.png`](benchmarks/results/per_target_calibration_curves.png) · [`benchmarks/results/phase2_validation_comparison.png`](benchmarks/results/phase2_validation_comparison.png) · [`benchmarks/results/sensitivity_analysis.png`](benchmarks/results/sensitivity_analysis.png).

## Phase 3 Highlights (Multi-Source Data, 4 Model Families, Layer C ADME & Uncertainty)

- **Layer C quantitative ADME (TDC, nested 5×3 scaffold CV, 4 families):** `Solubility_AqSolDB` (R² `0.796`, ρ `0.882`), `Caco2_Wang` (R² `0.671`, ρ `0.785`), `PPBR_AZ` (R² `0.324`, ρ `0.636`), `Clearance_Hepatocyte_AZ` (R² `0.195`, ρ `0.507`).
- **Harmonized ChEMBL + PubChem AID 1851 (Veith) CYPs:** zero leakage against `138` forbidden SMILES (incl. all 60 FDA DDI pair drugs). Promoted under zero-regression gate: `CYP2C19`.
- **Per-prediction uncertainty in Python & WebAssembly:** every classifier outputs calibrated `probability`, `prob_std`, **`90% CI`**, and `uncertainty_tier`; every regressor outputs **`90% PI`** (`pIC50`, `IC50`, `LD50`, and Layer C ADME).
- **Explicit scope & niche:** open-source, zero-upload specialist for **multi-organ mixture DDI, Phase I/II bioactivation, IVIVE exposure, and calibrated uncertainty** — a transparent second opinion rather than a full enterprise PBPK/3D replacement.
- **Artifacts:** [`models/layer_c_metrics.json`](models/layer_c_metrics.json) · [`models/phase3_curation_manifest.json`](models/phase3_curation_manifest.json) · [`models/phase3_model_selection_report.json`](models/phase3_model_selection_report.json) · [`benchmarks/results/phase3_model_and_data_gains.png`](benchmarks/results/phase3_model_and_data_gains.png).

## Phase 4 Highlights (Double-Blind Benchmark, External Validation Kit & Governance)

- **Pre-registered double-blind head-to-head (2,400 pairs, 6 balanced targets unseen by BOTH ADMETify & TDC):** ADMETify mean AUC **`0.7027`** (Brier `0.2298`, ECE `0.1020`) vs. ADMET-AI mean AUC **`0.7343`** (Brier `0.2521`, ECE `0.1938`). See per-target paired bootstrap 95% CIs and AD-gating gains in [`MODEL_CARDS.md`](MODEL_CARDS.md) and [`benchmarks/results/blind_head_to_head_comparison.png`](benchmarks/results/blind_head_to_head_comparison.png).
- **External lab prospective validation kit:** [`docs/EXTERNAL_VALIDATION_PROTOCOL.md`](docs/EXTERNAL_VALIDATION_PROTOCOL.md), [`docs/templates/external_validation_template.csv`](docs/templates/external_validation_template.csv), and `scripts/score_external_validation.py`.
- **Web-portal reproducibility batch:** 60-compound stratified blind subset in [`benchmarks/blind_portal_inputs/`](benchmarks/blind_portal_inputs/) ready for SwissADME, ADMETlab 3.0, and ProTox-3.0.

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
python3 scripts/run_phase2_validation.py
python3 benchmarks/run_sensitivity_analysis.py
python3 scripts/generate_docs.py --check
pytest -q
```

## Documentation, Governance, Licensing & Citation

- **Per-target model cards & limitations:** [`MODEL_CARDS.md`](MODEL_CARDS.md)
- **External lab validation SOP:** [`docs/EXTERNAL_VALIDATION_PROTOCOL.md`](docs/EXTERNAL_VALIDATION_PROTOCOL.md)
- **Reproducibility & SHA-256 checksums:** [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md)
- **Contributing & issue templates:** [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`DATA_UPDATE_POLICY.md`](DATA_UPDATE_POLICY.md) · [`SECURITY.md`](SECURITY.md)
- **Release history:** [`CHANGELOG.md`](CHANGELOG.md)
- **Citation & archival metadata:** [`CITATION.cff`](CITATION.cff) · [`.zenodo.json`](.zenodo.json)
- **Software license:** [MIT License](LICENSE) (third-party data attributions in [`.licenses/`](.licenses/))
