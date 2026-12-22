# Pre-Registered Double-Blind Head-to-Head Benchmark Protocol

> Frozen **before** model evaluation. All endpoints, novelty filters, sampling rules, decision thresholds, and statistical tests below are fixed a priori and must **never** be tuned on the blind test set.

## 1. Objective

Compare **ADMETify** against **ADMET-AI** (offline Chemprop-RDKit v1.x/v2.x ensemble, local GPU execution) and optional web-portal exports (**SwissADME**, **ADMETlab 3.0**, **ProTox-3.0**) on compounds that **neither ADMETify nor the TDC/Veith/hERG public training sets used by ADMET-AI have seen**.

## 2. Endpoints

Six balanced binary classification targets shared across ADMETify, ADMET-AI, SwissADME, and ADMETlab 3.0:

| Target | ADMET-AI Column | TDC Training Reference Excluded |
|---|---|---|
| `CYP1A2` | `CYP1A2_Veith` | `cyp1a2_veith.tab` |
| `CYP2C19` | `CYP2C19_Veith` | `cyp2c19_veith.tab` |
| `CYP2C9` | `CYP2C9_Veith` | `cyp2c9_veith.tab` |
| `CYP2D6` | `CYP2D6_Veith` | `cyp2d6_veith.tab` |
| `CYP3A4` | `CYP3A4_Veith` | `cyp3a4_veith.tab` |
| `hERG` | `hERG` | `tdc_herg.tab` |

*Exclusion note:* `P-gp` is excluded from the primary binary head-to-head panel because only 10 double-blind negative compounds exist in the local ChEMBL cache, which is insufficient for reliable class balance and tight 95% confidence intervals.

## 3. Double Zero-Leakage Blinding Criteria

A compound is eligible for a target's blind test set **if and only if** all of the following hold:

1. **Standardized organic domain:** Passes `core.chemistry.standardize_smiles()` with `applicability_domain["in_domain"] == True`.
2. **Unambiguous label:** Appears in exactly one class (`active` = `1` or `inactive` = `0`); conflicting active/inactive duplicates are discarded.
3. **Unseen by ADMETify:** `max_train_tanimoto < 0.999` against `QsarModelRegistry.load()._get_decoded_train_fps(target)` (ECFP4 chiral, 2048 bits).
4. **Unseen by ADMET-AI / TDC:** Both canonical SMILES **and** the 14-character InChIKey connectivity layer (`Chem.MolToInchiKey(mol)[:14]`) are absent from the corresponding TDC training reference file listed above.

## 4. Cohort Construction & Sampling Rule (`seed = 42`)

- For each target, sort eligible actives and inactives separately by **newest `min_document_year` first** (deterministic tie-break by canonical SMILES).
- Select up to **200 actives + 200 inactives** (`<= 400` compounds per target), prioritizing **at most 1 compound per Bemis–Murcko scaffold** first.
- Only if fewer than 200 unique scaffolds exist in a class, fill remaining slots with the newest remaining unique compounds from that class.
- Freeze the resulting cohort to `benchmarks/blind_head_to_head_cohort.json` before invoking any predictor.
- **Prospective post-2020 sub-cohort:** Separately report metrics restricted to `min_document_year >= 2020` on targets with sufficient balanced post-2020 records (`CYP1A2` and `CYP2C19`), strictly post-dating SwissADME (2017) and TDC Veith CYP datasets (2009/2011).

## 5. Pre-Specified Decision Thresholds (No Test-Set Tuning)

| Platform | Threshold Rule |
|---|---|
| **ADMETify** | Saved training-CV threshold `entry["threshold"]` from `models/qsar_inhibitors.joblib` |
| **ADMET-AI** | Fixed `0.50` (standard TDC / Chemprop binary cutoff) |
| **SwissADME** (`--portal-dir`) | Binary label: `Yes` -> `1`, `No` -> `0` |
| **ADMETlab 3.0** (`--portal-dir`) | Fixed `0.50` probability cutoff |
| **ProTox-3.0** (`--portal-dir`) | Binary label: `Active` -> `1`, `Inactive` -> `0` |

## 6. Primary Metrics & Statistical Inference

- **Discrimination:** `ROC-AUC`, `PR-AUC`, `MCC`, `sensitivity`, `specificity`.
- **Calibration:** `Brier score`, `Expected Calibration Error (ECE, 10 bins)`.
- **Uncertainty:** `1,000`-resample paired bootstrap 95% confidence intervals (`seed = 42`) for each platform and for paired differences:
  - `ΔROC-AUC = ROC-AUC(ADMETify) - ROC-AUC(ADMET-AI)`
  - `ΔMCC = MCC(ADMETify) - MCC(ADMET-AI)`
  - Two-sided bootstrap p-value from the centered sign fraction across valid bootstrap resamples.
- **Applicability-domain & novelty stratification:**
  - `high_confidence`: `s_max >= 0.45`
  - `borderline_or_ood`: `s_max < 0.45`
  - `strict_novelty`: `s_max < 0.70`

## 7. Web-Portal Reproducibility Subset

A stratified 60-compound batch (`5` active + `5` inactive per target, newest `min_document_year` first) is exported to `benchmarks/blind_portal_inputs/` for manual/browser submission to SwissADME, ADMETlab 3.0, and ProTox-3.0. Returned exports can be ingested directly via:

```bash
python3 benchmarks/run_blind_head_to_head.py --portal-dir benchmarks/blind_portal_exports
```

## 8. Integrity Commitment

Negative or mixed outcomes are reported verbatim alongside favorable results. Neither thresholds nor cohort membership may be revised after viewing blind test metrics.
