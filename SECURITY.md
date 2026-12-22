# Security Policy

## Supported Versions

| Version | Supported          |
|---------|--------------------|
| 0.25.x  | :white_check_mark: |
| < 0.25  | :x:                |

Only the latest `0.x` release receives security fixes. Upgrade with:

```bash
pip install --upgrade scpn-control
```

[SECURITY-INSIGHTS.yml](SECURITY-INSIGHTS.yml) restates this policy, the
maintainers and the security tools in the OpenSSF Security Insights 2.2.0
form.

## Reporting a Vulnerability

If you discover a security vulnerability in SCPN Control, please report it
responsibly:

1. **Preferred:** [GitHub Security Advisories](https://github.com/anulum/scpn-control/security/advisories/new)
2. **Email:** protoscience@anulum.li (subject: `[SECURITY] SCPN Control`)
3. **Do not** open a public GitHub issue for security vulnerabilities.

We will acknowledge receipt within 48 hours and aim to provide a fix within
7 days for critical issues.

## Scope

SCPN Control is a simulation and control library. Its default installation
handles no user authentication or financial data and exposes no network
service. The optional `ws` extra provides a WebSocket phase-stream server
(`scpn_control.phase.ws_phase_stream`) with HMAC API-key authentication and
optional TLS; it binds `127.0.0.1` by default and is a network service only
once a user installs that extra and starts the server. Security concerns are
primarily:

- Malicious input files (JSON configs, GEQDSK equilibria, NumPy `.npz`)
- Unsafe deserialization (serde, pickle, NumPy load)
- Numerical overflow / denial of service via pathological inputs
- Native code memory safety (Rust crates via PyO3)
- Supply chain integrity (dependency audit via `cargo-deny`)

The threat model is in [docs/threat_model.md](docs/threat_model.md): assets, entry points, threats with the rule
that answers each, and the residual risks.

## Hardening Measures

- **Input validation:** Public API boundaries enforce finite-float, integer,
  fraction, and 1D-array checks via `core/_validators.py`.
- **Rust:** `cargo deny` supply-chain policy enforced in CI.
- **Dependency audits:** CI audits every committed Python, Rust and Studio
  lock at each head with no severity threshold. An advisory is ignored only
  under one of the owner-granted, expiring exceptions below. The Studio lock
  audit runs through `tools/pnpm_audit_gate.py`. When no patched release
  exists, the repository owner may grant an exception in
  `.github/npm-audit-exceptions.json` for one advisory in one package. It names
  its reason, has scope `dev` and lasts one to seven days. The gate accepts
  that advisory only while the exception is active and only when every path to
  the package starts at a `devDependencies` entry. It fails again from the
  expiry date.
- **Python advisory exceptions:** `pip-audit` may ignore an advisory only while
  no fixed release exists and the repository owner has granted an exception for
  that one advisory. A comment paragraph beside the flag names the package, the
  advisory, the reason and a review-by date. `osv-scanner.toml` may suppress
  only the same advisories, no longer than that date.
  `tests/test_dependency_audit_policy.py` fails once the date has passed.
- **Rust advisory exceptions:** `cargo audit` (`.cargo/audit.toml`) and
  `cargo deny` (`deny.toml`) may ignore a RustSec advisory only while an
  owner-granted exception in `.github/rust-advisory-exceptions.json` is active:
  one advisory in one crate, scope `build`, one to seven days, with its reason.
  `tools/rust_advisory_exceptions.py` fails CI from the expiry date, when either
  ignore list differs from the active exceptions, and when the crate is
  reachable from a workspace member without passing a build dependency.
- **Checkpoint hygiene:** `torch.load(..., weights_only=True)` by default (no
  pickle code execution), plus a fail-closed weights-hash gate — when a digest is
  pinned (an explicit value or a `<checkpoint>.sha256` sidecar) the disruption
  model is verified before deserialisation and a mismatch is a hard error.
- **RNG isolation:** All stochastic modules use scoped `numpy.random.Generator`.
- **Pre-commit:** ruff, mypy, cargo fmt, merge-conflict, private-key detection.

## Known Limitations

- The residual risks listed in the threat model.
- No third-party security audit.
- No CVE history.

Contributions to improve security coverage are welcome.
