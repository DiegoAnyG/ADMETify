# External / Third-Party Laboratory Prospective Validation Protocol

Standard operating procedure (SOP) enabling an independent academic or industrial laboratory to prospectively validate **ADMETify** on newly synthesized or proprietary compounds **without transmitting chemical structures outside the laboratory**.

## 1. Zero-Upload Execution Guarantee

ADMETify runs 100% locally:
- **Python CLI:** executes offline against local `.joblib` model bundles.
- **Browser WebAssembly (`ADMET.ify`):** executes client-side inside the user's browser; zero SMILES are sent to any server.
- **Audit trail:** every run can export a SHA-256 stamped `.ify` session manifest recording the exact `engine_version`, parameters, and timestamps.

## 2. Pre-Registration & Blinding Workflow

1. **Freeze predictions before assay readout** (recommended for true prospective validation):
   - Assign anonymous `compound_id` codes (e.g., `LAB_001`).
   - Run ADMETify (`admetify` CLI or browser app) and archive the `.ify` manifest before measuring or unmasking experimental `IC50` / inhibition labels.
2. **Harmonize experimental ground truth** into `docs/templates/external_validation_template.csv`:
   - `compound_id`: unique anonymized identifier.
   - `smiles`: valid SMILES string (salts/counterions are standardized automatically via `core.chemistry.standardize_smiles()`).
   - `target`: ADMETify target symbol (e.g., `CYP1A2`, `CYP2C9`, `CYP2C19`, `CYP2D6`, `CYP3A4`, `hERG`, `COX-1`, `COX-2`, `P-gp`, `D2`, `5-HT2A`, etc. — see `MODEL_CARDS.md` for all 35 symbols).
   - `experimental_label` (optional for binary scoring): `1` = active (`IC50 <= 10 µM` recommended), `0` = inactive (`IC50 >= 30 µM` recommended). Compounds in the `10–30 µM` grey zone may be omitted from binary metrics while retained for continuous `pIC50` evaluation.
   - `experimental_ic50_uM` (optional for regression scoring): measured `IC50` (or `Ki`) in micromolar (`µM`). Converted internally to `pIC50 = 6 - log10(IC50_uM)`.
   - `assay_type`: short description (e.g., `patch_clamp_hERG`, `HLM_CYP3A4_midazolam`).
   - `source_lab`: collaborating lab identifier or internal project code.

## 3. Automated Scoring & Leakage Audit

Run the turnkey scoring script locally:

```bash
python3 scripts/score_external_validation.py \
  --input path/to/your_validation.csv \
  --out-json reports/external_validation_report.json \
  --out-md reports/external_validation_report.md
```

What the scorer reports automatically:
1. **Domain & leakage audit:**
   - Flags invalid SMILES and out-of-domain molecules (e.g., inorganic/organometallic complexes or `MW > 1200 Da`).
   - Checks `max_train_tanimoto` against ADMETify's training set for every `(compound, target)` pair.
   - Separates **strictly novel** pairs (`max_train_tanimoto < 0.999`) from accidental training-set overlaps (`>= 0.999`) so reported metrics are never inflated by memorization.
2. **Pre-specified binary metrics** (using each target's saved training-CV threshold — **zero re-tuning**):
   - `ROC-AUC`, `PR-AUC`, `MCC`, `sensitivity`, `specificity`, `Brier score`, `ECE`.
   - `1,000`-resample stratified 95% bootstrap CIs whenever `n >= --min-n-ci` and both classes are present.
   - Stratified breakdown by Applicability Domain tier: `high_confidence` (`s_max >= 0.45`), `borderline_extrapolation` (`0.20 <= s_max < 0.45`), and `out_of_domain` (`s_max < 0.20`).
3. **Continuous `pIC50` metrics** (when `experimental_ic50_uM` is supplied):
   - `RMSE`, `MAE`, `R²`, `Spearman ρ`, and empirical **`90% PI` coverage** (target ≈ `0.90`).

## 4. Reporting Failures & Limitations

To maximize scientific value, collaborating teams are encouraged to share anonymized aggregate metrics—and, when IP permits, individual failure modes (false positives/negatives with assay context)—using the [Model Accuracy Report issue template](https://github.com/DiegoAnyG/ADMETify/issues/new?template=model_report.yml).

Remember ADMETify's epistemic boundary: **absence of a panel alert (`no_panel_signal_unverified`) does not prove biological safety**, because targets outside the 35-protein panel and 3D enantioselective pocket effects are out of scope.
