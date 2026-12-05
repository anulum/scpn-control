# SCPN Control v0.25.0 Release Notes

v0.25.0 is a minor release for the v0.2x control-evidence line. It moves the
optional code-to-code TORAX path to TORAX 2.0.0, makes the MAST campaign
commands refuse outputs that would replace their inputs, binds the free-boundary
IDA adapter to FUSION 4.1 with JAX, and carries dependency, supply-chain and
public-surface hygiene work. TORAX 1.x is no longer supported, so the release
contains a behaviour-affecting change and is a minor (not patch) bump under 0.x
SemVer.

## What changed

### Breaking changes

- The optional `--with-torax` code-to-code path runs on TORAX 2.0.0 with the 2.0
  configuration schema and the same declared inputs; TORAX 1.x is no longer
  supported. The fifty-fold current-diffusion reduction becomes
  `current_diffusion_time_reduction_factor`, which in 2.0 acts on the
  poloidal-flux transient only. A run that TORAX stops with an error state is
  refused instead of reporting partial profiles.
- The fusion and all extras require `scpn-fusion[ml]>=4.1,<5.0`, which brings
  FUSION's own JAX range, and the DIII-D IDA free-boundary adapter admits only a
  final FUSION release spelling in `>=4.1,<5` before any solve.

### Validation and evidence fixes

- Eleven MAST disruption commands check every destination against their inputs,
  their own source and their other destination before reading anything; run as
  commands, refusals and input failures print one sentence and exit 2.
- Benchmark producers record checkout paths relative to the checkout through the
  new `scpn_control.benchmark_records.portable_argument`, so a regenerated report
  does not publish the host's directory layout.
- Two retained validation reports no longer name machine-local paths, and their
  lifecycle records name the commit that introduced the redacted bytes.
- `phase.plasma_knm` documents the executable coupling convention: row i is the
  source and column j the target.

### Security and supply chain

- `ndarray-linalg` links the system OpenBLAS through pkg-config instead of
  downloading Intel MKL, and the build-only advisory exceptions for that path are
  removed; `cargo audit` and `cargo deny` pass with no exception.
- The container build checks the rustup installer against its published digest
  and installs the pinned toolchain, and the toolchain contract tool holds the
  Dockerfile.
- The pushed-range guard refuses coordination records, session logs, agent rule
  files and agent state directories at any depth; ordinary lower-case rules pages
  are allowed. It runs under the macOS Bash 3.2 and reads CRLF pre-push input.
- The machine-path guard refuses machine-local paths in public data and
  documentation, including bare per-user or mounted-volume directories, and
  compares data suffixes in any letter case.
- The Studio web lock moves to patched cross-spawn (7.1.2) and ws (8.23.1); the
  Rust workspace takes sha2 0.11.3, io-uring 0.7.17 and z3 0.25; the pinned
  actions are cargo-deny-action v2.1.5, codeql-action v4.39.5,
  scorecard-action v2.6.0 and the current action-gh-release v3 commit.
- The Studio web lock also moves to minimatch 11.0.10 (GHSA-3924-r96c-gp9w), and
  the changed-Studio static profile is requalified for it.
- filelock moves to 4.3.2 in the hash-pinned CI sets and `uv.lock` (six
  advisories published on 2026-12-04, all fixed in 4.3.0), and `uv.lock`
  resolves jax and jaxlib 0.7.2 for the fusion extras.

## Evidence boundary

This release does not certify facility deployment, PREEMPT_RT operation,
external-code equivalence, P-EFIT predictive validity, TORAX parity, or plant
PCS readiness. The TORAX comparison remains a diagnostic run, not a recorded
benchmark. The release evidence remains a bounded software, CI, dependency, and
local validation checkpoint, and the strict admission gates keep facility,
measured-shot, target-hardware, and external-code claims blocked until matching
evidence exists.

## Publication boundary

This page records source-level release history only. Tag, package-index, hosted-CI, security, and deployment status are external mutable state and must be verified at the corresponding service; this document does not expose or prescribe release operations.

## Practical use and scope

Use this note to verify what changed in the 0.25.0 line.

- Upgrade from `0.24.0` for the TORAX 2.0.0 path, the MAST destination checks,
  the FUSION 4.1 binding and the supply-chain work; move any `--with-torax`
  environment from TORAX 1.x to TORAX 2.0.0 and install the fusion extras again
  so that FUSION's JAX range is present.
- Keep broader facility claims blocked unless their strict admission gates accept
  matching external, measured-shot, target-hardware, and review evidence.
