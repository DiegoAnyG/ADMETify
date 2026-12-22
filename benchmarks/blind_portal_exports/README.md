# Blind 60-Compound Web-Portal Exports

Status: `pending_online_upload` (in the 2026-12-22 run, the browser MCP session was unavailable because Chrome remote debugging was not attached after server restart; no CAPTCHA bypass or unauthorized scraping was attempted).

Upload the pre-frozen 60-compound inputs from `benchmarks/blind_portal_inputs/` and place the exported tables here:

- `swissadme_blind.csv` (from `http://www.swissadme.ch`)
- `admetlab3_blind.csv` (from `https://admetlab3.scbdd.com/server/screening`)
- `protox3_blind.json` (from `https://tox.charite.de/protox3/`)

Then ingest them without rebuilding the frozen cohort:

```bash
python3 benchmarks/run_blind_head_to_head.py --portal-dir benchmarks/blind_portal_exports
```
