# Blind 60-Compound Web-Portal Batch Inputs

Stratified prospective subset (`5` active + `5` inactive per target, newest `document_year` first) frozen from `benchmarks/blind_head_to_head_cohort.json`.

- **SwissADME** (`http://www.swissadme.ch`): paste `blind_portal_60_swissadme.txt`, export CSV as `benchmarks/blind_portal_exports/swissadme_blind.csv`.
- **ADMETlab 3.0** (`https://admetlab3.scbdd.com/server/screening`): upload `blind_portal_60_admetlab3.smi`, export CSV as `benchmarks/blind_portal_exports/admetlab3_blind.csv`.
- **ProTox-3.0** (`https://tox.charite.de/protox3/`): submit rows from `blind_portal_60_protox3.csv`, save JSON list as `benchmarks/blind_portal_exports/protox3_blind.json`.

Re-run scoring with:

```bash
python3 benchmarks/run_blind_head_to_head.py --portal-dir benchmarks/blind_portal_exports
```
