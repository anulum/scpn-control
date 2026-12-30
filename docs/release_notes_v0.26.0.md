<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SCPN Control — Release notes of version 0.26.0
-->

# SCPN Control v0.26.0 Release Notes

v0.26.0 is a minor release for the v0.2x control-evidence line. It installs
beside SCPN Phase Orchestrator 1.7, corrects the direction in which the Rust phase
step reads a coupling, corrects the Anderson mixing of the equilibrium solver, and
raises the lowest admitted releases of several dependencies to repaired ones. Some
results and some installations change, so it is a minor and not a patch release
under 0.x SemVer.

## What changed

### Changes that can break an installation or a call

- Python 3.11.5 is the lowest supported version; it was 3.11.0.
- The package requires `scpn-phase-orchestrator>=1.7.1,<1.8`. Release 0.25.0 asked
  for 1.4 and could not be installed beside 1.5 or later. Device diagnostic review
  admission accepts the published 1.7.1 wheel only.
- The extras `mast-data`, `mast-acquisition`, `all` and `dev` ask for Zarr 3.5 or
  later, which needs Python 3.12. On Python 3.11 they leave Zarr out, and MAST
  stores cannot be read there.
- PyTorch 2.15 is the only line that the extra `ml` admits: 2.16 removed
  TorchScript, which compiles one of the rollouts.
- `solve_free_boundary` refuses `max_outer_iter` below one, GEQDSK training refuses
  fewer than three samples and an equilibrium without a flux difference, and
  `tools/calibrate_gyro_bohm.py` refuses malformed tables.
- The former mu-synthesis names, the Kalman geometry alias and the former IMAS names
  still work and warn. Release 0.27.0 removes them.

### Results that change

- With the Rust extension, `UPDESystem.step`, `PyRealtimeMonitor` and the Rust
  `RealtimeMonitor` read a coupling matrix and a lag matrix that are not symmetric
  with source and target exchanged. They now read `K[n, m]` as source `n` to target
  `m`, as `KnmSpec` documents and the NumPy path always did. Repeat runs that used
  such a matrix with the extension. The Paper 27 and plasma builders give symmetric
  matrices, so their results stay.
- `UPDESystem(wrap=False)` returned wrapped phases with the extension. It no longer
  does.
- The `anderson` method of the Grad-Shafranov solve uses the least-squares weights.
  The DIII-D and SPARC configurations of the repository now converge; before, they
  did not.
- Checkpoint disruption metadata keeps the spread of the model itself as
  `model_risk_mean` and `model_risk_std` beside the combined statistics.

### Security and supply chain

- The declared ranges start at repaired releases of Zarr and numcodecs, pydantic,
  torch, streamlit and websockets. With numcodecs 0.15.1 a store that named the
  pickle codec ran code when it was read.
- Endpoints of a physics-debug provider match a policy prefix by scheme, host and
  port, no longer as text; a path with dot segments never matches. A redirect is
  followed only inside the policy, and one to another origin carries no headers of
  the caller.
- `sbom.json` lists the package and its locked runtime dependencies. The file of
  0.25.0 listed the tools of the release job.
- The published files carry build-provenance attestations.
- `docs/threat_model.md` states the assets, the entry points, fifteen threats with
  the file that answers each, and the residual risks.

### Stream client and documentation

- `examples/streamlit_ws_client.py` sends the key of the stream server, waits for
  the first frame before it sends a command, and reports a refused command without
  the text of the exception.
- The GPU image and the cluster template of the deployment page work with the
  current packages. A test holds the commands that the pages name against the
  repository.
- Commercial licences are offered on enquiry; the subscription tiers are gone.

## Evidence boundary

This release does not certify facility deployment, PREEMPT_RT operation,
external-code equivalence, P-EFIT predictive validity, TORAX parity, or plant
PCS readiness. The release evidence remains a bounded software, CI, dependency, and
local validation checkpoint, and the strict admission gates keep facility,
measured-shot, target-hardware, and external-code claims blocked until matching
evidence exists.

## Publication boundary

This page records source-level release history only. Tag, package-index, hosted-CI, security, and deployment status are external mutable state and must be verified at the corresponding service; this document does not expose or prescribe release operations.

## Practical use and scope

Use this note to verify what changed in the 0.26.0 line.

- Upgrade from `0.25.0` to install beside SCPN Phase Orchestrator 1.7.1 and for the
  repaired dependency ranges. Repeat Rust-backed phase runs with a directed coupling
  or a lag matrix, and equilibrium runs that used the `anderson` method.
- Keep broader facility claims blocked unless their strict admission gates accept
  matching external, measured-shot, target-hardware, and review evidence.
