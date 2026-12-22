# Changelog

All notable changes to **ADMETify** are documented in this file. The project follows Semantic Versioning.

## [Unreleased]

## [2.2.0] - 2026-12-22

### Phase 4 — Blind Head-to-Head Benchmark, External Validation Kit & Governance
- Add pre-registered double-blind head-to-head benchmark (`benchmarks/blind_benchmark_protocol.md`, `benchmarks/run_blind_head_to_head.py`) comparing ADMETify vs. offline ADMET-AI across 6 balanced targets strictly unseen by both ADMETify (`s_max < 0.999`) and TDC training sets (canonical SMILES + `InChIKey[:14]`), with paired bootstrap 95% CIs and 60-compound web-portal batch exports (`benchmarks/blind_portal_inputs/`).
- Add turnkey external laboratory prospective validation kit (`docs/EXTERNAL_VALIDATION_PROTOCOL.md`, `docs/templates/external_validation_template.csv`, `scripts/score_external_validation.py`) with automated leakage auditing, AD stratification, and 90% PI coverage scoring.
- Add community governance, archival metadata, and reproducibility documentation: `CONTRIBUTING.md`, `SECURITY.md`, `DATA_UPDATE_POLICY.md`, `REPRODUCIBILITY.md`, `.zenodo.json`, and `.github/` issue/PR templates.

### Phase 3 — Multi-Source Data, 4 Model Families, Layer C ADME & Uncertainty
- Add `grad_boost`/`grad_boost_reg` and `mlp_relu`/`mlp_reg` model families with exact Python <-> WASM parity in `core/qsar.py`, `scripts/export_web_bundle.py`, and `web/src/engine/admetifyEngine.js`.
- Add calibrated per-prediction uncertainty (`prob_std`, `90% CI`, `uncertainty_tier` for classifiers; `90% PI` for `pIC50`, `IC50`, `LD50`, and Layer C ADME regressors) across Python and WebAssembly UI.
- Add **Layer C** quantitative TDC ADME bundle (`models/layer_c_adme.joblib`, `core/adme_layer.py`): `Solubility_AqSolDB`, `Caco2_Wang`, `PPBR_AZ`, and `Clearance_Hepatocyte_AZ` evaluated with outer 5×3 nested scaffold CV.
- Curate harmonized ChEMBL + PubChem AID 1851 (Veith) CYPs (`138` forbidden benchmark SMILES excluded); promote `CYP2C19` under zero-regression gate (`0.801 -> 0.843` nested CV AUC; 22-combo Top-1 organ accuracy `86.4% -> 90.9%`).

### Phase 2 — Statistical Validation, Left-Censored Tobit & Sensitivity Analysis
- Add L2-regularized left-censored Tobit regressor (`core/tobit.py`) and full nested 5×3 Bemis–Murcko scaffold CV + chronological temporal split evaluation (`scripts/run_phase2_validation.py`, `models/phase2_validation_report.json`).
- Lock strictly pre-specified a priori thresholds with 95% bootstrap CIs across external benchmarks and sweep `Km`, `τ`, `θ`, and physiological multipliers in `benchmarks/run_sensitivity_analysis.py`.

### Phase 1 — Open-Science Foundations & Web UI Polish
- Add MIT `LICENSE`, `CITATION.cff`, `CHANGELOG.md`, and `scripts/generate_docs.py` (`--check`) to keep `README.md` and `MODEL_CARDS.md` strictly synchronized with JSON metrics.
- Add GitHub Actions CI workflow (`.github/workflows/ci.yml`) running `web` build, docs sync check, and full `pytest` suite on every push and pull request to `main`.
- Surface inline reliability notices for weak/sparse targets (`CYP2E1`, `5-HT2B`, `CYP2C19`, `MAO-A`, `BSEP`, `COX-1`), rule-only `UGT1A1`, regression-only `MRP2`, and low-prevalence `FDA ClinTox` inside the web UI.
- Replace geometric SVG mannequin with 7 pixel-registered medical-illustration RGBA layers (`web/src/assets/anatomy/`) dynamically tinted via sRGB `feComponentTransfer`, floating severity bars, and non-crossing pointer lines (`c1f394f`, `d2d674a`).
- Fix overlapping labels in `benchmarks/results/ad_degradation_curves.{png,svg}` and `benchmarks/run_external_benchmarks.py` (`d2d674a`).
- Polish web UI (`7b37a3b`): fix `renderViewMore` crash and add RCSB PDB 3D structure preview cards for the top affected targets.

## [2.1.0] - 2026-12-15

- Expand biological knowledge graph from 15 to **35 human targets** adding 20 Bowes et al. (2012) & CiPA safety pharmacology targets (`Cav1.2`, `Nav1.5`, `5-HT2B`, `ADRA1A`, `ADRB1`, `ADRB2`, `PDE3A`, `nAChR-a7`, `M1`, `M3`, `H1`, `D2`, `5-HT2A`, `MOR`, `SERT`, `DAT`, `NET`, `MAO-B`, `BCRP`, `MRP2`).
- Train **33 Platt-calibrated binary QSAR classifiers** (`<= 2:1` scaffold-diverse balancing) and **34 continuous `pIC50` regressors** across 60,965 ChEMBL pairs with 106 forbidden benchmark SMILES excluded.
- Raise 22-regimen clinical combination Safe vs. Contraindicated `ROC-AUC` from `0.9306` to **`0.9583`** (`0/8` safe flagged `CRITICAL`; `86.4%/90.9%` Top-1/Top-2 organ accuracy).

## [2.0.0] - 2026-12-15

- Introduce continuous `pIC50`-derived static IVIVE fractional target occupancy (`theta = m_t * C_u / (m_t * C_u + IC50)`) with 30x Redfern hERG safety margin and 10% (`theta >= 0.10`) mixture-convergence floor.
- Add Layer B TDC systemic and genotoxicity models (`AMES`, `LD50_Zhu` / UN GHS, `ClinTox`).
- Update client-side WebAssembly bundle and UI with explicit neutral `no_panel_signal_unverified` status.

## [1.0.2] - 2026-12-15

- Add mixture Applicability Domain gating, cascade deduplication, and saturable Michaelis-Menten Phase II conjugation (`Km = 1000 mg`).

## [1.0.1] - 2026-12-15

- Add pH 7.4 carboxylic-acid PK/BBB ionization physics, curated clinical organ relevance weights, and the 22-regimen clinical combination audit.

## [1.0.0] - 2026-12-14

- Launch reproducible SHA-256 `.ify` session manifest format and client-side WebAssembly app (`ADMET.ify`) with full Python <-> WASM parity (`<= 0.005`).
