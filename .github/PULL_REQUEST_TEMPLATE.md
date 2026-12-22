## Summary

- Short bullet summary of the change and scientific motivation.

## Checklist

- [ ] No benchmark leakage (forbidden benchmark & blind cohort SMILES excluded from training).
- [ ] No test-set threshold tuning (thresholds selected inside training CV).
- [ ] `python3 scripts/generate_docs.py --check` passes.
- [ ] `pytest -q` passes 100%.
- [ ] `cd web && npm run build` passes (if `web/` or `scripts/export_web_bundle.py` changed).
- [ ] `tests/test_web_parity.py` passes (`<= 0.005` tolerance) if scoring/model artifacts changed.
- [ ] Relevant limitations or negative results are documented honestly.
