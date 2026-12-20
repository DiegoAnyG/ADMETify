# Changelog

All notable changes to **ADMETify** are documented in this file. The project follows Semantic Versioning.

## [Unreleased]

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
