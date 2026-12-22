# Contributing to ADMETify

Thank you for helping improve **ADMETify**. Contributions that strengthen scientific rigor, data provenance, calibration, usability, or test coverage are welcome.

## Development Setup

```bash
git clone https://github.com/DiegoAnyG/ADMETify.git
cd ADMETify
pip install -e ".[dev]"
pytest -q
```

For web / WebAssembly changes (`web/`), install Node.js 20+:

```bash
cd web && npm ci && npm run build && cd ..
```

## Scientific Integrity Rules (Mandatory)

1. **Zero benchmark leakage:** Any new training or curation script **must** exclude the forbidden benchmark SMILES registry (clinical combinations, inactive controls, external FDA DDI pairs, and blind benchmark cohorts).
2. **No test-set threshold tuning:** Classification thresholds must be selected inside training CV (`inner_probs` / nested scaffold CV) and locked before external or blind evaluation.
3. **Honest reporting:** Report weak targets, applicability-domain degradation, and negative promotion-gate outcomes openly—never delete or hide failing benchmarks.
4. **Python ↔ WASM parity:** Any change affecting inference math, model serialization, or `ENGINE_VERSION` must re-export `web/public/admetify_weights.bin` and pass `tests/test_web_parity.py` (`<= 0.005` tolerance).

## Pull Request Checklist

Before opening a pull request, confirm all checks pass locally:

- [ ] `python3 scripts/generate_docs.py --check` exits `0` (run `python3 scripts/generate_docs.py` if JSON metrics changed).
- [ ] `pytest -q` passes 100% with zero failures.
- [ ] `cd web && npm run build` succeeds (if `web/` or `scripts/export_web_bundle.py` was modified).
- [ ] New model bundles pass the zero-regression promotion gate documented in [`DATA_UPDATE_POLICY.md`](DATA_UPDATE_POLICY.md).
- [ ] Commit messages are concise, changelog-style bullet lists.

## Reporting Scientific Issues

Found an inaccurate prediction or missing experimental caveat? Open a **Model Accuracy Report** issue using `.github/ISSUE_TEMPLATE/model_report.yml` with the SMILES, target symbol, primary experimental reference, and `.ify` SHA-256 hash when available.
