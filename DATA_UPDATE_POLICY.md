# Data Update & Model Promotion Policy

This policy governs how **ADMETify** refreshes public biomedical databases, prevents benchmark leakage, versions releases, and promotes retrained model artifacts.

## 1. Semantic Versioning (`MAJOR.MINOR.PATCH`)

- **`MAJOR` (`X.0.0`):** Breaking schema changes to `.ify` manifests, scoring architecture shifts (e.g., continuous IVIVE occupancy in `2.0.0`), or incompatible model bundle layouts.
- **`MINOR` (`x.Y.0`):** New targets, endpoints, model families, Layer C ADME additions, or promoted weights changing numerical predictions (e.g., `2.2.0`).
- **`PATCH` (`x.y.Z`):** Bug fixes, documentation refreshes, UI polish, and security patches without altering validated scoring outputs.

## 2. Refresh Cadence

| Data Source | Role | Recommended Cadence |
|---|---|---|
| **ChEMBL** (`IC50` / `Ki` / `pChEMBL`) | Layer A target classifiers & `pIC50` regressors | Semi-annual (every 6–12 months) or major ChEMBL release |
| **PubChem BioAssay (e.g., AID 1851 / Veith)** | Harmonized CYP screening augmentation | Annual |
| **TDC (Therapeutics Data Commons)** | Layer B toxicity (`AMES`, `LD50_Zhu`, `ClinTox`) & Layer C ADME (`AqSolDB`, `Caco-2`, `PPBR`, `Clearance`) | Annual or major TDC version |
| **HPA (IHC) & GTEx (v8+ RNA)** | Multi-organ expression weights | Annual / major atlas release |
| **FDA DDI & Clinical Combination Benchmarks** | Frozen zero-leakage validation sets | Append-only via new versioned files (never silently rewrite) |

## 3. Mandatory Zero-Leakage Registry

Every curation or retraining script must exclude all canonical SMILES (and `InChIKey[:14]` where applicable) present in:
1. `benchmarks/clinical_controls.json`
2. `benchmarks/chembl_inactives.json`
3. `benchmarks/clinical_combinations_panel.json`
4. `benchmarks/external_fda_ddi.json`
5. `benchmarks/blind_head_to_head_cohort.json` (when training prospective future models)

## 4. Zero-Regression Promotion Gate

No retrained `.joblib` model or `.bin` WASM bundle may replace production artifacts unless **all** criteria pass:

1. **Nested 5×3 Bemis–Murcko scaffold CV:** Statistically meaningful gain (or parity on calibration/MCC) over the incumbent model.
2. **Pre-specified external benchmarks:** No regression on the 22-regimen clinical combination panel (`ROC-AUC`, `0/8` safe flagged `CRITICAL`) or FDA DDI cohort (`AUC`, `MCC`).
3. **Python ↔ WASM parity:** `tests/test_web_parity.py` passes within `<= 0.005` tolerance.
4. **Reproducible documentation & checksums:** Regenerate `README.md`, `MODEL_CARDS.md`, `REPRODUCIBILITY.md`, and archive SHA-256 hashes of updated model files.
5. **Honest audit trail:** Record rejected candidates alongside promoted targets in `models/*_report.json` and `CHANGELOG.md`.
