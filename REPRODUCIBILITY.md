# Reproducibility & Archival Verification (`v2.2.0`)

This document records the exact software environment, random seeds, cryptographic SHA-256 checksums of shipped model artifacts, and one-command verification checklist for **ADMETify v2.2.0**.

## 1. Reference Runtime Environment

| Component | Verified Version |
|---|---|
| Python | `3.12.14` |
| RDKit | `2025.09.5` |
| scikit-learn | `1.9.0` |
| SciPy | `1.18.0` |
| NumPy | `2.5.2` |
| pandas | `3.0.5` |
| joblib | `1.5.3` |
| Matplotlib | `3.11.1` |
| pytest | `9.2.0` |
| Node.js (web build) | `22.24.0` |

*Deterministic random seed:* `42` across scaffold CV, nested CV, bootstrap confidence intervals (`n = 1,000`), and blind cohort sampling.

## 2. Shipped Model & WebAssembly Artifact Checksums (SHA-256)

| Artifact | SHA-256 |
|---|---|
| `models/qsar_inhibitors.joblib` | `5cb87bb8ce2b6aeda9a91dc2e9e7754424b0a70c1e72fa2b2e6e8acc30488052` |
| `models/qsar_pic50.joblib` | `91b4d0767fa7aa7f8fd43b6ee39a8660fc07ac7acfc0be2217a320b5a9eaa980` |
| `models/layer_b_toxicity.joblib` | `33cdc46c1560a76c7859466ff54711f6fab5264246b205706ab9f7afaf8b12d6` |
| `models/layer_c_adme.joblib` | `eae58d04384c2e6ff0b1822f66a307186a58333b7f8800c683c641e4f57ab0cf` |
| `web/public/data/admetify_bundle.json` | `e957e77bf697fccf3208cf977958f4816a4813a2a7f0ac03ce395c8f95c397c5` |
| `web/public/data/admetify_weights.bin` | `b46face4524593276095ae6a8d02433f1463de1368fac0f5f25287a02b286c30` |

Verify locally:

```bash
sha256sum \
  models/qsar_inhibitors.joblib \
  models/qsar_pic50.joblib \
  models/layer_b_toxicity.joblib \
  models/layer_c_adme.joblib \
  web/public/data/admetify_bundle.json \
  web/public/data/admetify_weights.bin
```

## 3. One-Command Verification Checklist

```bash
# 1. Docs strictly synchronized with repository JSON artifacts
python3 scripts/generate_docs.py --check

# 2. Rebuild browser WebAssembly static bundle
cd web && npm ci && npm run build && cd ..

# 3. Run full unit, leakage, calibration, uncertainty & Python<->WASM parity tests
pytest -q
```

## 4. Re-Running Validation & Benchmarks

```bash
# Phase 1–2 benchmarks & sensitivity sweeps
python3 benchmarks/run_combinations_benchmark.py
python3 benchmarks/run_external_benchmarks.py --ad-degradation
python3 scripts/run_phase2_validation.py
python3 benchmarks/run_sensitivity_analysis.py

# Phase 4 double-blind head-to-head benchmark (requires local admet-ai env)
python3 benchmarks/run_blind_head_to_head.py

# External/collaborating lab prospective CSV scoring
python3 scripts/score_external_validation.py \
  --input docs/templates/external_validation_template.csv \
  --out-json /tmp/demo_ext_val.json \
  --out-md /tmp/demo_ext_val.md
```

## 5. Archival Metadata

Software archival metadata for Zenodo / DOI minting is stored in [`.zenodo.json`](.zenodo.json) and [`CITATION.cff`](CITATION.cff) (ORCID: `0009-0001-7549-9673`, license: MIT).
