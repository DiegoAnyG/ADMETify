# ADMETify

An open-source, auditable prototype for holistic multi-organ hazard screening of **organic small-molecule compounds and mixtures** across **15 human safety, transporter, and metabolic targets**, backed by **ChEMBL**, hybrid **Human Protein Atlas (IHC) + GTEx Portal (RNA TPM)** tissue expression, lightweight scaffold-validated & Platt-calibrated **scikit-learn QSAR classifiers**, and a 2D SVG anatomical risk map.

> [!IMPORTANT]
> **Applicability Domain & Provenance:** ADMETify scopes to **organic small molecules** (`H, B, C, N, O, F, P, S, Cl, Br, I`, `>= 3` heavy atoms, `MW <= 1200 Da`) and explicitly rejects organometallics and inorganic complexes (e.g., dimethylmercury, cisplatin). Target inhibitors combine curated **ChEMBL** records (paginated `IC50/Ki pChEMBL >= 6.0` actives—or `>= 5.5` / `>= 5.0` fallback for sparse targets—and `>= 30 uM` inactives) with **Platt-calibrated `scikit-learn` QSAR classifiers** using chirality-aware ECFP4 fingerprints (`includeChirality=True`), nested-CV per-target MCC decision thresholds, and a dual **OECD Principle 3** Model Applicability Domain (`max_train_tanimoto >= 0.20` AND physicochemical descriptor bounding box on `mw`, `logp`, `tpsa`, `heavy_atoms`) plus stereoisomer-free (`isomericSmiles=False`) zero-leakage filtering. Organ expression combines **Human Protein Atlas** IHC profiles with **GTEx Portal** median RNA-seq TPM (`10/15` hybrid IHC+RNA, `5/15` GTEx RNA where HPA IHC is absent, `0/15` manual fallbacks). Please review the licensing notices in [`.licenses/`](.licenses/).

## Architecture (3 Layers)

1. **Data, Models & Curation Scripts (`data/`, `models/`, `scripts/`)**
   - `data/enzymes_subgraph.json`: Data-driven definition of target organs, ADME access gates, and **15 critical human targets** (`CYP3A4`, `CYP2D6`, `CYP2C9`, `CYP1A2`, `CYP2C19`, `CYP2E1`, `UGT1A1`, `AChE`, `COX-1`, `COX-2`, `MAO-A`, `ACE`, `hERG` / `KCNH2`, `BSEP` / `ABCB11`, and `P-gp` / `ABCB1`) with hybrid HPA IHC + GTEx median RNA TPM organ weights (`0/15` manual fallbacks).
   - `models/qsar_inhibitors.joblib` & `models/qsar_metrics.json`: Per-target Platt-calibrated `scikit-learn` classifiers (`CalibratedClassifierCV(method="sigmoid", cv=3)` over L2 `LogisticRegression` or balanced `RandomForestClassifier`) trained on non-benchmark ChEMBL actives + inactives for **14/15** qualifying targets (`CYP2E1` at `pChEMBL >= 5.5`; `BSEP` at `pChEMBL >= 5.0` transporter cutoff; `UGT1A1` skipped at 12 actives / 21 inactives; mean 5-fold Bemis-Murcko scaffold CV ROC-AUC `0.8932` with 95% bootstrap CIs, mean Brier score `0.1286`, mean ECE `0.1109`, nested-CV per-target MCC thresholds lifting mean sensitivity from `68.6%` to `80.3%` and mean MCC from `0.5811` to `0.6368`, bundle `6.30 MB`).
   - `scripts/curate_from_caches.py` & `scripts/train_qsar_models.py`: Reproducible curation and QSAR training pipelines enforcing stereoisomer-free (`isomericSmiles=False`) zero overlap with out-of-sample benchmarks.
2. **Cheminformatics, Bioactivation, QSAR & Mixture Engine (`core/`)**
   - `core/chemistry.py`: RDKit SMILES validation, salt stripping, neutralization, cached chirality-aware Morgan fingerprints (ECFP4, radius 2, 2048 bits, `includeChirality=True`), formal/permanent-charge and 3D-character (`Fsp3`, chiral centers, spiro/bridgehead) descriptors, stereocenter audit (`inspect_stereochemistry`), on-demand `ETKDGv3+MMFF94` 3D shape descriptors (`NPR1`, `NPR2`, `PBF`, `Rg`), and organic Applicability Domain checks.
   - `core/qsar.py`: 2058-dim chiral ECFP4+descriptor featurization, Murcko scaffold `GroupKFold` evaluation, Platt sigmoid calibration with Brier & Expected Calibration Error (ECE) scoring, 95% bootstrap ROC-AUC confidence intervals, strictly nested OOF MCC threshold selection, and 3-tier OECD Principle 3 Model Applicability Domain gating (`high_confidence >= 0.45`, `borderline_extrapolation` `0.20–0.45`, `out_of_domain < 0.20`, plus descriptor bounding box).
   - `core/admet_bridge.py`: Batched, cached (`canonical_smiles`) interface for optional `admet-ai` inference (`ADMETIFY_ADMET_PYTHON` over stdin-chunked IPC extracting `PPBR_AZ`, `VDss_Lombardo` with undershoot proxy guard, `HIA_Hou`, `Bioavailability_Ma`, `BBB_Martins`, `DILI`, `Pgp_Broccatelli`, `CYP*_Veith`, plus `AMES`/`ClinTox`/`LD50_Zhu`/`SR-ARE`/`SR-MMP`/`SR-p53`) with a deterministic RDKit physicochemical fallback.
   - `core/ivive.py`: Static IVIVE & administration-route exposure module (`oral` vs `iv`, daily `dose_mg`) modeling oral first-pass bioavailability (`F`), plasma unbound fraction (`f_up`), distribution volume (`Vdss`), systemic unbound `Cmax,u`, FDA portal hepatic inlet concentration (`I_in,max,u`), GI lumen concentration, and daily-dose DILI burden scaling (neutral `1.0x` when no dose is provided).
   - `core/bioactivation.py`: 16 literature-curated RDKit SMARTS rules detecting reactive-metabolite precursors, furoxans/benzofuroxans, heteroarene N-oxides, nitroheteroarenes, and direct electrophiles, plus an auditable RDKit `FilterCatalog` layer (`Brenk`, `PAINS`, `NIH`).
   - `core/metabolism.py`: 12 literature-curated RDKit reaction SMARTS rules for human Phase I biotransformation (ester/amide hydrolysis, oxidative desulfuration, primary alcohol oxidation, aromatic O-dealkylation, secondary/tertiary N-dealkylation, para-aminophenol quinoneimine oxidation, S-oxidation to sulfoxide/sulfone, aryl nitro reduction, and alkene epoxidation) plus 6 Phase II conjugation rules (`UGT1A1/1A9/2B7` glucuronidation, `SULT1A1` sulfation, `NAT1/2` acetylation, `GSTA1/M1/P1` GSH trapping, capped at `0.35` attenuation and modulated by physiological state capacity), with polyol/OOD guardrails and optional 2-generation cascades.
   - `core/physiology.py`: 4 auditable physiological/pathological context states (`healthy_basal`, `acute_inflammation` with inducible COX-2 and CYP phenoconversion, `hepatic_impairment` with depleted Phase II/GSH reserve and BSEP sensitivity, and `renal_impairment` with CKD cardiorenal vulnerability).
   - `core/mixture_engine.py`: Deterministic, order-independent rule engine (`ENGINE_VERSION = "1.0.1"`) computing bounded per-organ risk scores `[0.0, 1.0]`, joint parent + Phase I/II metabolite scoring (with formation-probability weighting, Phase II detoxification balance, physiological state modifiers, static IVIVE dose/route exposure scaling, 3-tier AD confidence/discordance audits, and ADME gates), parent- and metabolite-mediated mixture DDIs (biotransformation conflicts, CYP induction/bioactivation synergy, `UGT1A1` Phase II conjugation impairment, shared-pathway accumulation), and full JSON traceability.
   - `core/ify_format.py`: Reproducible `.ify` JSON session snapshot format (`format = "admetify.ify"`, `schema_version = "1.0.0"`, `manifest_sha256` core-rule integrity digest) enabling round-trip replay between Python CLI and client-side WebAssembly.
   - `core/cli.py` & `pyproject.toml`: Headless standalone CLI (`admetify` / `python -m core.cli`, zero Streamlit dependency) supporting `--smiles`, `--input` (`.csv` / `.smi` / `.txt` / `.ify` replay with per-row `dose_mg`/`route`), `--mode mixture|batch`, `--state`, `--dose`, `--route`, `--json-out`, `--csv-out`, `--svg-out`, and `--ify-out`.
3. **Client-Side Web App & 2D Visualization (`web/`, `assets/`, `app/`, `.github/workflows/`):**
   - `web/`: **ADMETify Web (`ADMET.ify`)** — a 100% client-side MolModa-style browser app (`@rdkit/rdkit` WASM + dedicated module Web Worker + static Vite bundle in `.github/workflows/deploy-web.yml`) executing molecular standardization, 2D SVG rendering, all 14 ChEMBL QSAR classifiers (`admetify_weights.bin`), 16 SMARTS bioactivation alerts, 12 Phase I / 6 Phase II rules, IVIVE exposure scaling, and `.ify` import/export locally on the user's device without uploading SMILES to any backend server. Verified within `<= 0.005` organ-score parity against local Python `rdkit_fallback` across `16` stress compounds, mixtures, physiological states, and `.ify` round-trips (`tests/test_web_parity.py`). Note: `admet-ai` 41-endpoint TDC inference, RDKit `FilterCatalog` (`Brenk`/`PAINS`/`NIH`), and 3D `ETKDGv3` conformers run in local Python mode, while the *"Run with VINA"* modal prepares a `.smi` + `.ify` handoff bundle for P2 PoliScreen/AutoDock Vina workflows.
   - `assets/body_map.svg` & `app/`: Python 2D anatomical SVG renderer and legacy Streamlit prototype (`app/streamlit_app.py`).

## Installation

Core headless package + CLI (`rdkit`, `scikit-learn`, `joblib`, zero Streamlit dependency):

```bash
pip install -e .
```

Full UI + dev dependencies:

```bash
pip install -r requirements.txt
```

Optional ML ADMET backend (recommended in an isolated environment):

```bash
pip install -r requirements-admet.txt
export ADMETIFY_ADMET_PYTHON=/path/to/admet-env/bin/python
```

## Running the Headless CLI, Web App, Tests & Benchmarks

```bash
# Headless CLI & reproducible .ify snapshot
admetify --smiles "Benzofuroxan:[O-][n+]1onc2ccccc21" --dose 100 --route oral --json-out out.json --svg-out out.svg --ify-out session.ify
admetify --input session.ify --json-out replay.json
python -m core.cli --input library.csv --mode batch --state acute_inflammation --csv-out summary.csv

# Client-side WebAssembly UI (runs 100% in browser)
python3 scripts/export_web_bundle.py
cd web && npm install && npm run dev   # or npm run build -> web/dist/

streamlit run app/streamlit_app.py
pytest -q
python benchmarks/run_benchmarks.py
python benchmarks/run_external_benchmarks.py
python benchmarks/run_external_benchmarks.py --ad-degradation
python benchmarks/run_external_benchmarks.py --compare-admet-ai --admet-python $ADMETIFY_ADMET_PYTHON
python benchmarks/calibrate_threshold.py
```

### Large-Scale External Clinical Validation

Evaluated strictly out-of-sample (zero parameter/threshold tuning to external cohorts) across **10,088** clinical compounds and **60** FDA DDI pairs (`benchmarks/run_external_benchmarks.py`, curves in [`benchmarks/results/external_roc_pr_curves.svg`](benchmarks/results/external_roc_pr_curves.svg)):

| External Cohort | Valid In-Domain `n` | ROC-AUC [95% CI] | PR-AUC | Key Finding |
|---|---:|---:|---:|---|
| **FDA Clinical DDI Pairs** (`external_fda_ddi.json`) | `60` (`30+ / 30-`) | **`0.9656`** `[0.9197, 1.0000]` | **`0.9673`** | `96.7%` sensitivity, `86.7%` specificity, `MCC = 0.838` |
| **TDC P-gp (`pgp_broccatelli`, Novel)** | `1,153` (`1,219` all) | **`0.8938`** `[0.8741, 0.9124]` | **`0.9119`** | Generalizes cleanly to molecules absent from ChEMBL training (`maxSim < 1.0`) |
| **TDC hERG (`herg`, Novel)** | `554` (`654` all) | **`0.8498`** `[0.8165, 0.8826]` | **`0.9214`** | Strong cardiac safety ranking on unseen hERG compounds (`Spec = 96.0%`) |
| **B3DB Blood-Brain Barrier** (Meng et al., 2021) | `7,752` | **`0.8247`** `[0.8141, 0.8346]` | **`0.8454`** | pH 7.4 physicochemical BBB gate (`90.7%` sensitivity, `66.3%` specificity) |
| **TDC DILI (`dili`, Liver Score)** | `467` | `0.5577` `[0.5080, 0.6112]` | `0.5809` | Outperforms standalone Pfizer 3/75 (`AUC = 0.4286`); confirms clinical DILI requires daily dose & immune/mitochondrial kinetics |
| **Multi-Drug Clinical Combinations** (`clinical_combinations_panel.json`) | `22` regimens | **`0.7847`** *(Safe vs Contraindicated)* | — | `90.9%` Top-2 primary organ accuracy; `0` false Lungs/Brain inflations |

#### Chemical-Novelty AD Degradation & Selective Prediction (`hERG` & `P-gp`)

Evaluated across nearest-neighbor ChEMBL Tanimoto similarity bins and selective AD cutoffs on unseen TDC compounds (`benchmarks/run_external_benchmarks.py --ad-degradation`, curves in [`benchmarks/results/ad_degradation_curves.svg`](benchmarks/results/ad_degradation_curves.svg)):

| Target (Novel Cohort) | `<0.30` Bin | `0.30–0.50` Bin | `0.50–0.70` Bin | `>=0.70` Bin | High-Conf AD (`>=0.45`) |
|---|---:|---:|---:|---:|---|
| **TDC hERG** (`n=554`) | `0.8180` (`n=243`) | `0.8769` (`n=144`) | **`0.9157`** (`n=87`) | `0.8272` (`n=80`) | Cov `33.9%`, AUC **`0.8585`**, PR **`0.9499`**, Spec `92.7%` |
| **TDC P-gp** (`n=1,153`) | `0.8324` (`n=492`) | `0.8272` (`n=273`) | `0.8970` (`n=210`) | **`0.9121`** (`n=178`) | Cov `37.0%`, AUC **`0.8963`**, PR **`0.9820`**, Spec `96.4%` |

#### Optional ML Backend Ablation (`rdkit_fallback` vs. batched `admet-ai`)

> [!NOTE]
> `admet-ai` Chemprop ensembles were trained on TDC cohorts including `BBB_Martins` and `DILI`; `admet-ai` metrics below (`benchmarks/results/admet_ai_ablation.json`) therefore serve as an **in-distribution ML reference** alongside strictly zero-leakage RDKit heuristics and scaffold-CV ChEMBL QSAR models.

| Cohort | Backend | ROC-AUC [95% CI] | PR-AUC | Key Detail |
|---|---|---:|---:|---|
| **B3DB BBB** (`n=7,752`) | `rdkit_fallback` | `0.7863` `[0.7745, 0.7965]` | `0.8169` | `MCC = 0.5144`, `Sens = 92.1%`, `Spec = 54.0%` |
| **B3DB BBB** (`n=7,752`) | `admet_ai` (`BBB_Martins`) | **`0.8994`** `[0.8916, 0.9066]` | **`0.9225`** | `MCC = 0.6688`, `Sens = 90.7%`, `Spec = 74.7%` (`+0.1131` AUC) |
| **TDC DILI** (`n=467`) | `rdkit_fallback` (`organ-liver`) | `0.5587` `[0.5120, 0.6079]` | `0.5525` | `Pfizer 3/75`: `AUC = 0.4286`, `MCC = 0.0102` |
| **TDC DILI** (`n=467`) | `admet_ai` (`organ-liver`) | `0.5710` `[0.5238, 0.6195]` | `0.5972` | `admet-ai DILI head` *(in-distribution)*: `AUC = 0.9265`, `PR = 0.9191`, `MCC = 0.7484` |

### Out-of-Sample Benchmark Summary (QSAR vs. Tanimoto Baseline)

| Metric | Tanimoto Baseline (`use_qsar=False`) | QSAR + Dual Model AD (`use_qsar=True`) |
|---|---:|---:|
| ChEMBL Confirmed Inactives Specificity (`>= 50 uM`, n=20) | `55.0%` | **`85.0%` (+30.0%)** *(with nested MCC thresholds)* |
| Benign Negative Controls Specificity (n=5) | `100.0%` | `100.0%` |
| Clinical Single-Positive Sensitivity (n=11) | `90.9%` | **`100.0%`** (Top-2 organ accuracy `90.9%`) |
| Mixture DDI / Induction Detection Rate (n=5) | `80.0%` | **`100.0%`** |
| Organometallic Out-of-Domain Rejection (n=3) | `100.0%` | `100.0%` |
| Phase I Metabolism Activation / Bioactivation (n=5) | `20.0%` (`simulate_metabolites=False`) | **`100.0%` (`+80.0%` ablation gain)** |
