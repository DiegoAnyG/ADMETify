# External Web Portal Exports

This directory receives exported CSV/JSON tables from external ADMET/toxicity web servers for automated ingestion into `benchmarks/results/platform_comparison_report.json`.

## 1. SwissADME (`http://www.swissadme.ch`)
- Input file: `benchmarks/external_portal_inputs/swissadme_22_smiles.txt`
- Paste all 22 `SMILES Name` lines into the SwissADME SMILES input box and click **Run**.
- Click **CSV** (above the results table) to export and save as:
  `benchmarks/external_portal_exports/swissadme_results.csv`

## 2. ADMETlab 3.0 (`https://admetlab3.scbdd.com/server/screening`)
- Input file: `benchmarks/external_portal_inputs/admetlab3_22_smiles.smi`
- Upload `admetlab3_22_smiles.smi` under Screening / Batch SMILES Evaluation.
- Download the CSV result table and save as:
  `benchmarks/external_portal_exports/admetlab3_results.csv`

## 3. ProTox-3.0 (`https://tox.charite.de/protox3/`)
- Input file: `benchmarks/external_portal_inputs/protox3_12_priority.csv`
- Submit the 12 priority SMILES (ProTox-3.0 evaluates single SMILES per form submission; select all toxicity models including Organ Toxicity, Tox21 Stress Response, and Toxicity Targets).
- Save exported/recorded LD50 (mg/kg), Toxicity Class (I–VI), Hepatotoxicity, Neurotoxicity, Nephrotoxicity, Cardiotoxicity, AMES/Mutagenicity, and Cytotoxicity rows into:
  `benchmarks/external_portal_exports/protox3_results.csv`
