# Security Policy

## Privacy & Execution Model

**ADMETify** is designed so proprietary chemical structures remain under user control:
- The **WebAssembly browser app (`ADMET.ify`)** runs 100% client-side. No SMILES, structures, doses, or session manifests are uploaded to any backend server.
- The **Python CLI** executes locally and offline against persisted `.joblib` artifacts (optional live API calls only occur when explicitly invoking curation scripts or optional third-party bridges).
- **`.ify` session manifests** embed SHA-256 hashes of inputs, configuration, and outputs to detect accidental corruption or tampering.

## Supported Versions

| Version | Supported |
|---|---|
| `2.2.x` | Yes |
| `2.1.x` | Security fixes only |
| `< 2.1.0` | No |

## Reporting a Vulnerability

If you discover a security issue (e.g., unsafe deserialization in custom model loading, XSS in the browser UI, or dependency vulnerability), please **do not** open a public issue with exploit details.

Email **Diego Anaya** at `1173610@alumnos.ujed.mx` with:
1. A clear description of the vulnerability and affected component/version.
2. Minimal reproduction steps or proof of concept.
3. Suggested mitigation (if available).

We aim to acknowledge reports within **5 business days** and publish patched releases with clear notes in `CHANGELOG.md`.

## Notes on Serialized Artifacts

Only load `.joblib` model bundles obtained from the official repository or built locally from verified scripts. Do not load untrusted third-party pickle/joblib files.
