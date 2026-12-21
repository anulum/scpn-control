**Capability inventory:** each count is read from the repository tree.

| Surface | Count |
| --- | ---: |
| Package version | 0.25.0 |
| Python requirement | >=3.11.5,<3.14 |
| Project scripts | 1 |
| Public API exports | 51 |
| Python control/physics modules | 287 |
| Python public classes | 601 |
| Rust source files | 67 |
| Rust PyO3 exports | 39 |
| Validation scripts | 275 |
| Optional extras | 25 |
| Python test files | 901 |
| Public documentation pages | 82 |
| GitHub Actions workflows | 26 |

**Evidence roots:** `src/scpn_control/core`, `src/scpn_control/control`, `src/scpn_control/phase`, `src/scpn_control/scpn`, `src/scpn_control/reactor_semantic_admission`, `scpn-control-rs/crates`, `validation`, `tests`, `docs`, and `.github/workflows`.

Refresh with `python tools/capability_manifest.py`; enforce with `python tools/capability_manifest.py --check`.
