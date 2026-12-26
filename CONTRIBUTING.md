# Contributing to scpn-control

## Development setup

```bash
git clone https://github.com/anulum/scpn-control.git
cd scpn-control
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pre-commit install
```

The repository pins Rust `1.101.0` with `rustfmt` and `clippy` in
`rust-toolchain.toml`; Rustup selects it automatically for the PyO3 crates.
Hosted fuzzing separately uses the dated `nightly-2026-12-25` toolchain. Check
the complete local/hosted pin contract before changing either toolchain:

```bash
python tools/check_rust_toolchain_contract.py
```

Then run the applicable Rust gates:

```bash
cd scpn-control-rs
cargo test
cargo clippy -- -D warnings
```

To build the Python extension module from Rust:

The Rust crates link the system OpenBLAS, so install its development files first, where `pkg-config` can find them (Debian and Ubuntu: `sudo apt-get install libopenblas-dev`).

```bash
pip install maturin
cd scpn-control-rs/crates/control-python
maturin develop --release
```

## Private operational records

TODOs, audits, handovers, strategy, and workflow-control records are private
operational material. They are ignored, excluded from MkDocs and distribution
artifacts, and checked by `tools/check_docs_internal_private.py` in preflight
and CI. Do not force-add, re-include, or paste private operational material into
tracked public documents.

## Preflight (blocks push)

One-time setup:

```bash
git config core.hooksPath .githooks
```

This wires `tools/preflight.py` as a pre-push hook. It runs the CI's static,
test and Rust gates locally, in the order of `GATES` in `tools/preflight.py`,
after a Python-compatibility check and, when `requirements/` changed, a
hash-pin check. Every command of the static-governance workflow is among the
gates, except the commit-message check, which needs the pushed range. To run
manually:

```bash
python tools/preflight.py            # every gate (static, tests, Rust)
python tools/preflight.py --no-tests # without the pytest and native test gates
python tools/preflight.py --coverage # pytest with the 100 % coverage gate
python tools/preflight.py --no-rust  # without the cargo gates
```

Do not bypass the hook. A gate that fails is repaired before the push.

## Running tests

Pre-commit hooks (ruff, mypy, yaml, whitespace):

```bash
pre-commit run --all-files    # check everything
pre-commit run ruff            # single hook
```

Python (run focused tests locally; CI enforces the full-suite 100% coverage gate):

```bash
pytest tests/test_nengo_snn_wrapper.py  # example: choose the module for your change
```

Rust (5 crates: control-core, control-math, control-types, control-control, control-python):

```bash
cd scpn-control-rs
cargo test --workspace
```

Type checking (scoped to configured files only):

```bash
mypy
```

## Code style

This project enforces an anti-slop policy. Follow the private local rule stack when available. Public summary:

**Comments** exist only to cite papers/equations, state non-obvious assumptions,
or mark `TODO(gh-ISSUE):` items. Delete anything that restates what the code does.

**Names** must describe what code does, not what it aspires to be.
A 2-layer MLP is `DynamicsMLP`, not `NeuralODEDynamics`.
Gradient descent on an action sequence is `trajectory_optimizer`, not `NMPC`.

**Magic numbers** require a source citation or a named constant with units:

```python
COULOMB_LOG = 15.0  # dimensionless, Wesson Ch.14
```

**No trivial wrappers.** If a function body can be inlined at the call site, inline it.

**No cargo-cult typing.** Type hints are mandatory on public API signatures.
Internal helpers do not need annotations nobody checks.

**Commit messages**: a Conventional Commits subject, `type(scope): summary`, where the type is one of build,
chore, ci, docs, feat, fix, perf, refactor, revert, security, style or test; imperative mood, under 72
characters, no filler. The `conventional-subject` commit-msg hook and the CI commit check refuse other forms.
`fix(control): correct the Riccati sign in the H-inf observer` -- not a paragraph about what
was comprehensively addressed.

## Submitting changes

Contributors without write access work in a fork. Maintainers push finished
commits to `main` after every gate has passed.

1. Fork the repository and create a feature branch off `main`.
2. Keep commits atomic. One logical change per commit.
3. Open a pull request against `main`.
4. CI must pass (lint, type-check, pre-commit, pytest matrix,
   cargo test/clippy/deny/audit/bench, maturin interop, JAX parity,
   SNN (pure LIF+NEF), coverage gate, RMSE gate, notebook smoke).
5. At least one maintainer review is required before merge.

If your change touches Rust code, ensure `cargo clippy -- -D warnings` is clean.
If your change touches Python public API, add or update tests.

## Reporting issues

File issues at <https://github.com/anulum/scpn-control/issues>.

Include:

- Python version, OS, Rust toolchain version (if relevant)
- Minimal reproduction steps
- Full traceback or error output

For security vulnerabilities, email protoscience@anulum.li directly.
Do not open a public issue.

## License

scpn-control is licensed under AGPL-3.0-or-later (commercial licensing available).

By submitting a pull request, you agree that your contribution is licensed
under AGPL-3.0-or-later.
