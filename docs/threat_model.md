# Threat model

This document states what SCPN Control protects, who can supply input to it, which threats are answered by code in
this repository and which are not. Each rule names the file that implements it.
[SECURITY.md](https://github.com/anulum/scpn-control/blob/main/SECURITY.md) gives the reporting route and the detail
of the dependency audits and their exceptions. [Fuzzing](validation/fuzzing.md) describes the fuzzed surfaces.

## 1. Scope

SCPN Control is a simulation and control library with a command-line tool. Its default installation opens no network
port. It is research software: it is not a plant control system, and it holds no credential for a device, a
facility or a data service.

In scope: the Python package, the Rust crates and their Python extension, the optional WebSocket phase stream, the
UDP transport bridge, the native solver bridge, the readers of stored files, the Studio frontend remote, the
release artefacts and the CI that builds them.

Out of scope: the security of the host and its network; the physical correctness of a model; the external
gyrokinetic codes a user installs; the hosting of a dashboard; services a user connects the library to.

## 2. Assets

| Asset | Why it matters |
|-------|----------------|
| Integrity of a computed result or a control proposal | A wrong result can mislead a study or a downstream controller |
| Integrity of evidence and benchmark records | They carry the claims made about the software |
| The phase-stream API key | Whoever holds it can send commands to a running stream |
| Integrity of released artefacts | Users install the wheel and the sdist; a release also carries an SBOM and a checksum list. No container image is published |
| Availability of a running stream | A stream that stops responding stops serving its clients |

## 3. Trust boundaries and entry points

| Entry point | Supplied by | Trust | Handling |
|-------------|-------------|-------|----------|
| Numeric arguments of the public API | Caller | Untrusted values | Finite, range and shape checks in `core/_validators.py` |
| G-EQDSK equilibrium files | A file | Untrusted bytes | `core/eqdsk.py` bounds the grid and contour sizes before allocating and refuses non-finite values |
| NumPy `.npz` archives | A file | Untrusted bytes | `_npz.py` reads with pickling disabled after checking the declared decompressed size against a cap |
| Disruption model checkpoints | A file | Untrusted bytes | `control/disruption_checkpoint.py` loads weights only, never pickled code. A digest is verified before deserialising when one is pinned; without a pin the file is loaded as found |
| Solver checkpoints and JSON configurations | A file | Untrusted bytes | `core/checkpoint.py` checks the schema version and that every number is finite. The file carries no digest |
| Real-data manifests | A file | Untrusted bytes | `core/real_data_manifest.py` verifies the artefact digest when asked to |
| Evidence, certificate and admission records | A file | Untrusted bytes | `benchmark_record_integrity.py`, `core/ida_same_case_evidence.py`, `scpn/runtime_safety_certificate.py` and `reactor_semantic_admission/admission.py` recompute the SHA-256 digests the records carry; see the residual risks for what a digest does not prove |
| Reactor configuration and code-exchange text read by the Rust crates | A file | Untrusted bytes | `scpn-control-rs/crates/control-types/src/config.rs` refuses a grid axis below its minimum at parse time; `scpn-control-rs/crates/control-core/src/vmec_interface.rs` and `scpn-control-rs/crates/control-core/src/bout_interface.rs` parse text; all three are fuzzed |
| Facility data services | The user's installation and access | Trusted | `core/imas_adapter.py` and `core/mdsplus_acquisition.py` are optional adapters; this repository owns no endpoint and no credential for them |
| WebSocket phase-stream clients | Network peer | Untrusted | `phase/ws_phase_stream.py`; see section 4 |
| UDP transport bridge of the Rust extension | Network peer | Untrusted | `scpn-control-rs/crates/control-python/src/transport_bridge.rs` sends snapshot datagrams, by default to a multicast group, and listens for heartbeats only when a heartbeat port is set; see section 4 and the residual risks |
| Studio frontend remote | Browser of a signed-in portal user | Untrusted | `studio-web/src/auth.ts` asks the same-origin session endpoint with the browser's credentials and a time limit; `studio-web/src/feed.ts` reads a published feed. The remote sends no other request |
| Model-provider endpoints for the physics debugger | Configuration | Semi-trusted | `physics_debug.py` allows loopback endpoints only, unless remote providers are enabled |
| Native C++ solver library | This repository's source, or a path from the environment | Trusted build output | `core/hpc_bridge.py`; see section 4 and the residual risks |
| External gyrokinetic codes | The user's installation | Trusted | `core/gk_tglf.py`, `core/gk_gene.py`, `core/gk_gs2.py`, `core/gk_cgyro.py` start the executable found on the search path; see the residual risks |
| Environment variables | Operator | Trusted | Carry the stream key (`SCPN_PHASE_WS_API_KEY`), the solver library path and its switches (`SCPN_SOLVER_LIB`, `SCPN_ALLOW_EXTERNAL_SOLVER_LIB`, `SCPN_ALLOW_NATIVE_BUILD`), and the heartbeat settings (`SCPN_CONTROL_HEARTBEAT_KEY_FILE`, `SCPN_CONTROL_HEARTBEAT_ALLOWED_SOURCE`, `SCPN_CONTROL_HEARTBEAT_BIND_HOST`) |

## 4. Threats and the rules that answer them

| ID | Threat | Rule | Where |
|----|--------|------|-------|
| T-1 | A stored file executes code when loaded | The package contains no `eval`, `exec`, `pickle`, `marshal` or YAML load call; NumPy archives are read with pickling disabled; model checkpoints are loaded as weights only | `_npz.py`, `control/disruption_checkpoint.py` |
| T-2 | A crafted file exhausts memory | Equilibrium grids and contours are bounded before allocation; an archive whose declared decompressed size exceeds the cap is refused | `core/eqdsk.py`, `_npz.py` |
| T-3 | Non-finite or out-of-range numbers corrupt a computation | Public boundaries check for finite values, ranges and shapes | `core/_validators.py` |
| T-4 | A model checkpoint is replaced | When a digest is pinned, by argument or by a sidecar file, it is verified before the file is deserialised and a mismatch is an error | `control/disruption_checkpoint.py`, `control/disruption_checkpoint_integrity.py` |
| T-5 | An unauthenticated peer commands a phase stream | The stream refuses to start without an API key unless client authentication is switched off explicitly; the key has a minimum length and is compared in constant time; a token in the query string is refused unless enabled | `phase/ws_phase_stream.py` |
| T-6 | A stream is reachable from the network by accident, or in clear text | The stream binds to loopback by default. Outside loopback it refuses to start without a key, and without TLS unless insecure remote binding is enabled explicitly | `phase/ws_phase_stream.py`, `cli.py` |
| T-7 | A client floods a stream or sends oversized or unknown commands | Messages above a size limit are refused; commands are rate limited per client and per peer address; the number of clients is capped; only listed actions are accepted; an origin allowlist can be set | `phase/ws_phase_stream.py` |
| T-8 | A debugger request, or a redirect of it, reaches an unintended host or scheme | Only endpoints under an allowed prefix are requested; openers carry no file, FTP or data handler; a redirect target is checked by the same rule, and a redirect to another origin carries none of the caller's headers | `physics_debug.py` |
| T-9 | A substituted native solver is loaded or compiled | The library path must be absolute and have a library suffix; a path from the environment must lie inside the package unless an override is set; the C++ source is compiled only when `SCPN_ALLOW_NATIVE_BUILD=1` is set and its SHA-256 matches the shipped manifest | `core/hpc_bridge.py`, `core/solver_manifest.json` |
| T-10 | A command is built from input and run through a shell | Every subprocess is started from an argument list, without a shell | `core/hpc_bridge.py`, `core/gk_tglf.py`, `core/gk_gene.py`, `core/gk_gs2.py`, `core/gk_cgyro.py`, `core/ida_same_case_evidence.py`, `scpn/compiler.py` |
| T-11 | A dependency with a known vulnerability, or a tampered action, enters a build | Actions are pinned by commit; Python, Rust and Studio locks are audited; runner egress is recorded; pull requests get a dependency review; lock files are scanned weekly | `.github/workflows/ci-security-supply-chain.yml`, `.github/workflows/dependency-review.yml`, `.github/workflows/osv-scan.yml`, `tools/pnpm_audit_gate.py`, `tools/rust_advisory_exceptions.py` |
| T-12 | A released artefact is replaced | The wheel and the sdist get a build provenance attestation and are published to PyPI through trusted publishing, without a long-lived token. The release sdist, its SBOM and the checksum list get a build provenance attestation. `Dockerfile` is a local build definition: no workflow builds, signs or publishes an image | `.github/workflows/publish-pypi.yml`, `.github/workflows/release.yml` |
| T-13 | A parser crashes or misbehaves on hostile input | The Rust input surfaces are fuzzed nightly; the Python parsers are covered by property tests on every commit | `.github/workflows/fuzz-nightly.yml`, `tests/test_untrusted_parser_fuzz_properties.py` |
| T-14 | A defect in the source goes unnoticed | Static analysis runs on the source in CI | `.github/workflows/codeql.yml`, `.github/workflows/ci-security-supply-chain.yml` |
| T-15 | A forged or replayed heartbeat keeps the transport bridge's watchdog satisfied | A heartbeat is accepted only from the allowed source address, with the exact frame length and marker, a valid HMAC-SHA-256 tag and a counter above the last one. The key is read from a regular file that is no symbolic link, is closed to group and others and holds 32 to 64 bytes. The listener binds to loopback by default | `scpn-control-rs/crates/control-python/src/transport_bridge.rs` |

## 5. Residual risks

These are known and not removed by this repository.

- **An unpinned model checkpoint is loaded as found.** Without a pinned digest the disruption checkpoint is not
  verified. It is still loaded as weights only. Pin a digest for any checkpoint you did not produce.
- **Solver checkpoints carry no digest.** `core/checkpoint.py` validates the shape of the file, not its origin.
- **The native solver runs with the process's privileges.** A library at the package's solver path is loaded as is.
  The override `SCPN_ALLOW_EXTERNAL_SOLVER_LIB=1` admits any absolute library path from `SCPN_SOLVER_LIB`, and a
  library path given as an argument in Python is loaded from any absolute path without that override. Protect the
  installation directory and the environment, and pass only library paths you trust.
- **External gyrokinetic codes are found on the search path.** Whatever executable of that name comes first is
  started, with the process's privileges and with a time limit. Control the search path.
- **Client authentication of the stream can be switched off on loopback, and TLS can be switched off for a remote
  bind.** Both need an explicit setting. Without client authentication and without a key, the stream accepts
  commands from every local user and process of a shared host; the embedded mode of
  `examples/streamlit_ws_client.py` runs that way. A bind outside loopback always needs a key, and a configured
  key is always checked. With insecure remote binding the key travels in clear text.
- **Transport snapshots are neither encrypted nor authenticated.** The UDP transport bridge sends its datagrams
  as they are, by default to a multicast group; any host that receives them can read them, and a receiver cannot
  tell them from forged ones. The heartbeat watchdog is off unless a heartbeat port is set.
- **A digest inside a record does not prove who wrote it.** The SHA-256 digests in evidence, benchmark, debugger
  and manifest records detect corruption and edits that were not resealed. Someone who can rewrite a record can
  rewrite its digest. Authenticity needs a pin outside the record, such as the Git commit that holds it.
- **The Rust configuration reader sets no size limit and checks no digest.** It reads the whole file before it
  parses it.
- **The container image sets no unprivileged user.** `Dockerfile` runs the command-line tool as the image's default
  user. Its default command opens no port.
- **The dashboards are examples.** `streamlit_app.py` and `dashboard/control_dashboard.py` start a Streamlit
  application. Its bind address and access control are those of the Streamlit configuration, not of this
  repository. `examples/streamlit_ws_client.py` sends the stream key of its environment to the address that its
  operator gave, so everyone who can open its page uses the stream with that key.
- **No third-party security assessment** has been made of this repository.
- **A result is not a safe action.** SCPN Control does not prove that a control proposal is safe for a device. The
  receiving system must apply its own limits.

## 6. Assumptions

- The operator controls the host, its environment variables, its search path and the installation directory.
- A phase stream that is reachable from another host runs with a key and TLS.
- Files from an unknown source are treated as untrusted and, for model checkpoints, pinned by digest.

## 7. Review

This document is reviewed when an entry point is added or changed, and before each minor release.
`tests/test_threat_model.py` fails when a file named here no longer exists.
