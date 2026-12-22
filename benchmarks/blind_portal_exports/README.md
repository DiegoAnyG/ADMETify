# Blind 60-Compound Web-Portal Exports

Status: `executed_live` (`2026-12-22`, via Chrome DevTools MCP; zero CAPTCHAs, zero rate limits, zero bypasses).

## Captured Exports

- **`swissadme_blind.csv`** — `60/60` rows evaluated live at `http://www.swissadme.ch` (result job `1594092920`, `CYP1A2/2C19/2C9/2D6/3A4 inhibitor` binary `Yes/No`).
- **`admetlab3_blind.csv`** — `60/60` rows (`122` endpoints, `0` nulls) evaluated live at `https://admetlab3.scbdd.com/server/screening` (result job `695f9bd418271a171797928346`, `CYP*-inh` & `hERG` probabilities).

## Re-Ingest Command

```bash
python3 benchmarks/run_blind_head_to_head.py --portal-dir benchmarks/blind_portal_exports
```
