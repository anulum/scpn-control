<p align="center">
  <img src="docs/scpn_control_header.png" alt="SCPN-CONTROL — Formal Stochastic Petri Net Engine" width="100%">
</p>

<p align="center">
  <a href="https://github.com/anulum/scpn-control/actions"><img src="https://github.com/anulum/scpn-control/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/anulum/scpn-control/actions/workflows/docs-pages.yml"><img src="https://github.com/anulum/scpn-control/actions/workflows/docs-pages.yml/badge.svg" alt="Docs Pages"></a>
  <a href="https://pypi.org/project/scpn-control/"><img src="https://img.shields.io/pypi/v/scpn-control" alt="PyPI version"></a>
  <a href="https://pypi.org/project/scpn-control/"><img src="https://img.shields.io/pypi/pyversions/scpn-control" alt="Python versions"></a>
  <a href="https://pepy.tech/project/scpn-control"><img src="https://static.pepy.tech/badge/scpn-control" alt="All-time downloads"></a>
  <a href="https://scpn-control.streamlit.app"><img src="https://static.streamlit.io/badges/streamlit_badge_black_white.svg" alt="Open in Streamlit"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0-blue.svg" alt="License: AGPL-3.0-or-later"></a>
  <a href="https://api.reuse.software/info/github.com/anulum/scpn-control"><img src="https://api.reuse.software/badge/github.com/anulum/scpn-control" alt="REUSE status"></a>
  <a href="https://scorecard.dev/viewer/?uri=github.com/anulum/scpn-control"><img src="https://api.scorecard.dev/projects/github.com/anulum/scpn-control/badge" alt="OpenSSF Scorecard"></a>
  <a href="https://www.bestpractices.dev/projects/12176"><img src="https://www.bestpractices.dev/projects/12176/badge" alt="OpenSSF Best Practices"></a>
  <a href="https://orcid.org/0009-0009-3560-0851"><img src="https://img.shields.io/badge/ORCID-0009--0009--3560--0851-green.svg" alt="ORCID"></a>
  <a href="https://arxiv.org/abs/2004.06344"><img src="https://img.shields.io/badge/Kuramoto_ref-2004.06344-b31b1b.svg" alt="Kuramoto-Sakaguchi reference"></a>
  <a href="docs/REVIEWER_PAPER27_INTEGRATION.pdf"><img src="https://img.shields.io/badge/Paper_27-PDF-informational.svg" alt="Paper 27 PDF"></a>
  <a href="https://codecov.io/gh/anulum/scpn-control"><img src="https://codecov.io/gh/anulum/scpn-control/branch/main/graph/badge.svg" alt="codecov"></a>
  <a href="https://anulum.github.io/scpn-control/"><img src="https://img.shields.io/badge/docs-GitHub%20Pages-blue.svg" alt="Documentation"></a>
  <a href="https://doi.org/10.5281/zenodo.18804939"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.18804939.svg" alt="DOI"></a>
  <a href="https://buy.stripe.com/4gM00kbiMdjAberaYz5J601"><img src="https://img.shields.io/badge/sponsor-Stripe-635bff.svg" alt="Sponsor"></a>
  <a href="https://github.com/sponsors/anulum"><img src="https://img.shields.io/github/sponsors/anulum?logo=github&label=Sponsor" alt="GitHub Sponsors"></a>
  <a href="https://buymeacoffee.com/anulum"><img src="https://img.shields.io/badge/Buy%20Me%20a%20Coffee-anulum-ffdd00?logo=buymeacoffee&logoColor=black" alt="Buy Me a Coffee"></a>
</p>

---

# SCPN Control

**SCPN Control** is a research-grade control and validation package for fusion
plasma control loops. It turns stochastic Petri-net logic into executable
neuro-symbolic controllers, surrounds those controllers with runtime
pre/post-condition contracts, and connects them to equilibrium, transport,
disruption, digital-twin, and hardware-in-the-loop evidence gates.

The practical purpose is simple: help fusion teams decide whether a controller
idea is safe enough, fast enough, reproducible enough, and well-evidenced enough
to move from notebook experiments toward a facility control-system review.

## Who it is for

- Fusion control researchers prototyping PCS logic, NMPC, SNN, disruption, and
  mitigation controllers.
- Tokamak and stellarator programmes that need replayable validation artefacts
  before promoting algorithms toward hardware tests.
- Fusion startups that need a compact control package rather than a broad solver
  laboratory.
- Universities teaching plasma control, formal methods, differentiable physics,
  and control-system safety cases.
- Investors, grant reviewers, and collaborators who need to understand which
  claims are already evidenced and which claims are still blocked by external
  data, external codes, target hardware, or facility access.

## What the package does

- Compiles stochastic Petri nets into spiking-neural control artefacts with
  bounded marking, transition, and temporal-logic evidence.
- Runs control-facing equilibrium and transport facades for controller tuning,
  replay, and validation admission.
- Provides NMPC, robust control, phase-dynamics, reinforcement-learning,
  digital-twin, WebSocket, CODAC/EPICS-facing, and hardware evidence surfaces.
- Captures validation results as checksum-bound JSON/Markdown reports instead
  of unverifiable claims.
- Keeps facility-grade promotion fail-closed until the required measured-shot,
  public-reference, external-code, hardware, or independent-review artefacts
  are supplied and admitted.

## Read this first

| If you are... | Start with | Why |
| --- | --- | --- |
| New to the package | [Quick Start](#quick-start), then [Onboarding](docs/onboarding.md) | Confirms installation and explains the three-layer mental model. |
| Evaluating market or collaboration value | [Why it matters](#why-it-matters), [Use Cases](docs/use_cases.md), [Compute and Validation Collaboration](docs/compute_validation_financing.md) | Shows the practical control-evidence workflow and reviewable contribution interfaces. |
| Reviewing claims | [Limitations & Honest Scope](#limitations--honest-scope), [Production Readiness](docs/production_readiness.md), [Validation](docs/validation.md) | Separates bounded repository evidence from facility, external-code, and deployment claims. |
| Building a controller | [Python in 30 Seconds](#python-in-30-seconds), [Tutorials](docs/tutorials.md), [API Reference](docs/api.md) | Moves from SPN/SNN basics to control and validation surfaces. |
| Preparing a release or audit | [Benchmarks](docs/benchmarks.md), [Validation Summary](docs/validation_summary.md), [Changelog](docs/changelog.md) | Shows persisted evidence, benchmark boundaries, and release history. |

## Relationship to SCPN Fusion Core

`scpn-control` is the compact controller-facing package in the SCPN ecosystem.
It owns the admission contracts, replay metadata, runtime safety boundaries,
control APIs, documentation, and release evidence needed by controller users.

[`scpn-fusion-core`](https://github.com/anulum/scpn-fusion-core) is the broader
solver and physics laboratory. Solver experiments and broad physics kernels
mature there first; `scpn-control` ports or wraps the subset that has a clear
control-loop contract.

The split avoids double work: FUSION-CORE advances physics breadth, while
CONTROL turns selected physics into auditable controller surfaces.

SCPN-PHASE-ORCHESTRATOR provides canonical reactor-semantic and complete
eight-axis regime-assessment byte contracts. CONTROL admits those artifacts
only through separate digest-bound review gates. The current MIF assessment
profile is deliberately abstaining and non-actionable; it is evidence custody,
not regime classification or permission to actuate. See the
[regime-assessment admission guide](docs/control/reactor_regime_assessment_admission.md).

[`scpn-quantum-control`](https://github.com/anulum/scpn-quantum-control) is the
third repository in the ecosystem: it owns quantum disruption classifiers,
Qiskit/PennyLane execution, and quantum phase-dynamics variants. `scpn-control`
consumes a bounded control adapter for the quantum disruption path rather than
re-implementing it. The full three-repository ownership split and the contracts
between the repositories are documented in
[the architecture guide](docs/architecture.md#scpn-ecosystem-and-cross-repository-contracts).

### Group: SCPN Systems Integration and Control

`scpn-control` is one of four projects in the **SCPN Systems Integration and
Control** group:

| Project | Function | Status |
|---------|----------|--------|
| [SCPN Phase Orchestrator](https://github.com/anulum/scpn-phase-orchestrator) | Phase and synchronisation analysis with sealed, replayable evidence; a required dependency of this package | PyPI 1.7.1; the next release requires >=1.7.1,<1.8, release 0.25.0 requires >=1.4.3,<1.5 |
| SCPN Control (this repository) | Fusion plasma control loops with physics and hardware-in-the-loop evidence gates | PyPI 0.25.0, alpha |
| SCPN Studio Platform | Shared SDK and evidence standard for scientific studios; optional `studio` extra | PyPI 0.11.4; source not public |
| SCPN Studio Hub | Federating Hub that hosts the Control studio panel and audits studio evidence | In development; not publicly released |

The [group map](https://github.com/anulum/scpn-phase-orchestrator/blob/main/docs/group_map.md)
shows the declared package relationships between them. Its arrows are
packaging relationships, not runtime validation.

## Why it matters

Fusion control software is usually split across offline modelling codes,
facility-specific PCS infrastructure, and ad-hoc research notebooks. SCPN
Control aims to fill the missing middle layer: an installable control package
that can express novel neuro-symbolic controllers, run fast local validation,
and produce evidence suitable for review.

The current differentiators are formal Petri-net safety evidence,
differentiable physics/control facades, local-first LLM-assisted physics-gap
triage, quantum-disruption bridge contracts, strict public-data admission, and
release artefact gates. These are valuable only when the evidence boundary is
honest, so this repository distinguishes library readiness from facility
certification throughout the documentation.

## What it is in one sentence

SCPN Control is the controller-facing evidence layer for fusion software: it
helps teams convert controller ideas into executable artefacts, attach physics
and runtime assumptions, run bounded validation, and decide what can or cannot
be claimed before facility promotion.

## The product boundary

SCPN Control is intentionally not a monolithic replacement for established
facility tools. It sits between four worlds that are often disconnected:
research notebooks, physics solvers, plant-control infrastructure, and safety
review. The package provides the contract layer between those worlds.

| Boundary | SCPN Control role | What still belongs elsewhere |
| --- | --- | --- |
| Controller design | SPN/SNN, NMPC, robust control, and digital-twin control contracts; phase-oscillator research models | Site-specific PCS implementation, reactor-specific oscillator identification, and operator procedures |
| Physics coupling | Control-grade facades, differentiable paths, replay metadata, validation admission | Broad solver development and full physics campaigns, primarily in SCPN Fusion Core or external codes |
| Evidence | Schema-versioned JSON/Markdown artefacts, checksums, unit contracts, strict validators | Facility sign-off, independent V&V, and regulator or plant acceptance |
| Deployment preparation | Runtime security boundaries, target-hardware evidence hooks, CODAC/EPICS/HIL artefact admission | Commissioned plant deployment and machine-protection qualification |

## Historical v0.22.1 checkpoint

The current package version is in the generated capability inventory below.
The v0.22.1 patch release hardened the post-0.22 control-evidence checkpoint.
It fixed deterministic disruption replay percentile handling, added a bounded
RZIP Riccati fallback for local numerical-stack failures, refreshed generated
capability metadata, and consolidated the studio-web dependency maintenance
stack. That checkpoint did not
relax the facility, target-hardware, P-EFIT, PREEMPT_RT, TORAX, or
external-code evidence gates.

- Disruption replay post-processing now uses deterministic linear interpolation
  instead of NumPy scalar-percentile calls on the affected SPI, halo-current,
  and runaway-electron diagnostics.
- `RZIPController` now attempts a bounded NumPy discrete-Riccati fallback before
  the existing zero-gain fail-closed path when SciPy/NumPy validation fails.
- Generated capability inventory metadata is aligned with the tracked NTM
  coverage and statistics-helper additions.
- The studio-web maintenance stack is consolidated on `main`, with green
  install, typecheck, lint, format, coverage, and Module Federation build gates.
- Open dependency PRs, security alert surfaces, and failed/cancelled Actions
  history were resolved before the release was cut.

## Why this has market value

Fusion organisations spend significant time proving that a controller result is
not just an attractive plot. They need reproducibility, claim discipline,
security boundaries, and a path from local validation to external review. SCPN
Control packages that work into a reusable layer. The immediate market value is
shorter review cycles, clearer due-diligence artefacts, better collaboration
with facilities and external-code owners, and a concrete compute-validation
funding plan instead of vague claims.

The strongest near-term applications are controller concept review, formal
safety-case preparation, public-data validation campaigns, differentiable
controller tuning, target-hardware latency evidence, and local or air-gapped
physics debugging. The project deliberately keeps broader facility claims
blocked until the required external artefacts exist.

> **Neuro-symbolic control with formal safety contracts.** SCPN Control compiles
> Stochastic Petri Nets into spiking neural network controllers and runs them
> behind pre/post-condition contracts checked on every control action, in a
> runtime-selectable stack alongside PID, nonlinear MPC, and H∞ — no GPU required.
> The retained native-handoff report records a 5.619 µs P50 active cycle on its
> named GitHub Actions host, but the effective native step is 179.687 µs and
> the wall-time speed-up is 1.024x. Its evidence class is `local_proxy`, runtime
> admission is `fail`, and production claims are disallowed. This is not an
> end-to-end plant loop; diagnostics, reconstruction, transport, scheduling,
> I/O and actuation remain outside that measurement.
> Benchmark methodology and per-backend tables: [benchmarks](docs/benchmarks.md).
> See [competitive analysis](docs/competitive_analysis.md) for methodology and
> [production readiness](docs/production_readiness.md) for deployment limits.
>
> **Status: Alpha / Research.** This is not a commissioned plant PCS. Public
> full-fidelity facility claims remain blocked unless the corresponding strict
> validation gate admits real measured-shot, public-reference, external-code,
> target-hardware, and review artefacts. The open model-data alignment gaps are
> tracked in the [validation deficiencies register](docs/validation_deficiencies.md).

## Capability Inventory

<!-- capability-snapshot:start -->
**Capability inventory:** each count is read from the repository tree.

| Surface | Count |
| --- | ---: |
| Package version | 0.25.0 |
| Python requirement | >=3.11.5,<3.14 |
| Project scripts | 1 |
| Public API exports | 51 |
| Python control/physics modules | 287 |
| Python public classes | 601 |
| Rust source files | 68 |
| Rust PyO3 exports | 39 |
| Validation scripts | 275 |
| Optional extras | 25 |
| Python test files | 909 |
| Public documentation pages | 82 |
| GitHub Actions workflows | 26 |

**Evidence roots:** `src/scpn_control/core`, `src/scpn_control/control`, `src/scpn_control/phase`, `src/scpn_control/scpn`, `src/scpn_control/reactor_semantic_admission`, `scpn-control-rs/crates`, `validation`, `tests`, `docs`, and `.github/workflows`.

Refresh with `python tools/capability_manifest.py`; enforce with `python tools/capability_manifest.py --check`.
<!-- capability-snapshot:end -->

## Quick Start

```bash
pip install scpn-control                        # core (numpy, scipy, click)
pip install "scpn-control[dashboard,ws]"        # + Streamlit dashboard + WebSocket
pip install "scpn-control[fusion-data]"         # + real IMAS-Python and OMAS adapters
pip install "scpn-control[mast-data]"           # + real consolidated MAST Zarr conversion
scpn-control demo --steps 1000
scpn-control benchmark --n-bench 5000
```

FAIR-MAST level2 acquisition runs from a source checkout with the
`mast-acquisition` extra, which adds the anonymous S3 provider to Zarr 3. Both
MAST extras need Python 3.12 or later to read a store: the repaired releases of
Zarr and numcodecs do not support Python 3.11, where the extras leave them out.
See the [acquisition API and commands](docs/api.md#mast-native-source-acquisition).

For development (editable install):

```bash
git clone https://github.com/anulum/scpn-control.git
cd scpn-control
pip install -e ".[dev]"
```

### Python in 30 Seconds

```python
from scpn_control.core.jax_gs_solver import jax_gs_solve
psi = jax_gs_solve(NR=33, NZ=33, Ip_target=1e6, n_picard=40, n_jacobi=100)

from scpn_control.scpn.structure import StochasticPetriNet
from scpn_control.scpn.compiler import FusionCompiler
net = StochasticPetriNet()
net.add_place("idle", initial_tokens=1.0)
net.add_place("heating"); net.add_transition("ignite")
net.add_arc("idle", "ignite"); net.add_arc("ignite", "heating")
net.compile()
artifact = FusionCompiler().compile(net)  # SPN -> SNN
```

Full walkthrough: `python examples/quickstart.py`

## Documentation and Tutorials

- Documentation site: <https://anulum.github.io/scpn-control/>
- Local docs index: `docs/index.md`
- Benchmark guide: `docs/benchmarks.md`
- Notebook tutorials:
  - `examples/neuro_symbolic_control_demo.ipynb`
  - `examples/q10_breakeven_demo.ipynb`
  - `examples/snn_compiler_walkthrough.ipynb`
  - `examples/paper27_phase_dynamics_demo.ipynb` — Knm/UPDE + ζ sin(Ψ−θ)
  - `examples/snn_pac_closed_loop_demo.ipynb` — model-internal SNN-PAC-Kuramoto loop
  - `examples/streamlit_ws_client.py` — live WebSocket phase sync dashboard

Build docs locally:

```bash
python -m pip install -e ".[docs]"
mkdocs serve
```

Execute all notebooks:

```bash
python -m pip install "scpn-control[viz]" jupyter nbconvert
jupyter nbconvert --to notebook --execute --output-dir artifacts/notebook-exec examples/q10_breakeven_demo.ipynb
jupyter nbconvert --to notebook --execute --output-dir artifacts/notebook-exec examples/snn_compiler_walkthrough.ipynb
```

Optional notebook (requires `sc_neurocore` available in environment):

```bash
jupyter nbconvert --to notebook --execute --output-dir artifacts/notebook-exec examples/neuro_symbolic_control_demo.ipynb
```

## Features

### Control and formal methods

- **Petri Net to SNN compilation** -- translates stochastic Petri nets into
  spiking neural controller artefacts with LIF neurons and bitstream metadata.
- **Bounded, model-level formal methods** -- over the compiled Petri-net skeleton,
  *not* the controller implementation or the plasma physics: exact finite-marking
  reachability, marking-bound and place-invariant checks, transition liveness, and
  bounded temporal response specifications, with optional Z3 bounded model checking
  of the transition relation, a Lean-proved pulsed-FSM model, runtime
  pre/post-condition assertions on every action, and fail-closed proof-manifest
  validation. This is bounded software evidence, not verification of the controller
  code or the physics.
- **Controller families** -- PID, MPC, NMPC, H-infinity, Riccati state feedback,
  gain-scheduled, sliding-mode, fault-tolerant, SNN, and reinforcement-learning
  research controllers.
- **Robust control** -- normalized continuous-time DGKF H-infinity
  output-feedback synthesis, bounded static mu-analysis, degraded-mode
  operation, and shape-control surfaces with explicit admission boundaries.
  The H-infinity theorem covers the admitted unsaturated continuous linear
  interconnection; sampled execution, clipping, and reactor performance require
  separate evidence.

### Physics and differentiable facades

- **Grad-Shafranov facades** -- fixed-boundary and experimental free-boundary
  equilibrium paths with L/H-mode profiles and JAX-differentiable research
  surfaces where JAX is available.
- **Transport and scenario management** -- integrated transport, current
  diffusion, sawteeth, NTM, SOL, scenario scheduling, and ITER/NSTX-U presets.
- **Gyrokinetic research surfaces** -- nonlinear delta-f GK, local dispersion,
  TGLF-like native approximations, kinetic electron/species tooling,
  collision/operator research paths, and JAX backend parity evidence. Full
  quantitative GK claims still require external-code validation on identical
  inputs.
- **Neural transport and equilibrium** -- QLKNN-style and neural-equilibrium
  surrogate paths with strict reference-admission boundaries.

### Runtime, evidence, and deployment preparation

- **Rust acceleration** -- PyO3 bindings for SCPN activation, marking update,
  Boris integration, SNN pools, and MPC kernels.
- **Benchmark admission** -- persisted benchmark-regression reports validate
  digests, thresholds, sample counts, hardware context, and claim text before
  release preflight can use bounded local latency metadata. This does not rerun
  benchmarks or establish freshness on the current host.
- **Native-build security** -- optional C++ solver compilation is gated,
  checksum-bound, compiler-admitted, environment-reduced, symlink-hardened, and
  atomically published.
- **Digital twin integration** -- telemetry ingest, replay metadata,
  closed-loop simulation, EFIT-facing contracts, and flight-simulator surfaces.
- **Disruption prediction** -- ML disruption and mitigation research surfaces.
  Facility-facing disruption claims remain blocked without measured databases
  and strict admission.

## Architecture

```text
src/scpn_control/
+-- scpn/              # Petri net -> SNN compiler
|   +-- structure.py   #   StochasticPetriNet graph builder
|   +-- compiler.py    #   FusionCompiler -> CompiledNet (LIF + bitstream)
|   +-- contracts.py   #   ControlObservation, ControlAction, ControlTargets
|   +-- controller.py  #   NeuroSymbolicController (main entry point)
+-- core/              # Physics solvers + plant models (73 modules)
|   +-- fusion_kernel.py           # Grad-Shafranov equilibrium (fixed + free boundary)
|   +-- integrated_transport_solver.py  # Multi-species transport PDE
|   +-- gyrokinetic_transport.py   # Quasilinear TGLF-10 (ITG/TEM/ETG)
|   +-- ballooning_solver.py       # s-alpha ballooning eigenvalue ODE
|   +-- sawtooth.py                # Kadomtsev crash + Porcelli trigger
|   +-- ntm_dynamics.py            # Modified Rutherford NTM + ECCD stabilization
|   +-- current_diffusion.py       # Parallel current evolution PDE
|   +-- current_drive.py           # ECCD, NBI, LHCD deposition models
|   +-- sol_model.py               # Two-point SOL + Eich heat-flux width
|   +-- rzip_model.py              # Linearised vertical stability (RZIp)
|   +-- integrated_scenario.py     # Full scenario simulator (ITER/NSTX-U presets)
|   +-- stability_mhd.py           # 5 MHD stability criteria
|   +-- scaling_laws.py            # IPB98y2 confinement scaling
|   +-- neural_transport.py        # QLKNN-10D trained surrogate
|   +-- neural_equilibrium.py      # PCA+MLP GS surrogate (research-path speedup, not P-EFIT validated)
|   +-- ...                        # 14 more (eqdsk, uncertainty, pedestal, ...)
+-- control/           # Controllers (optional deps guarded)
|   +-- h_infinity_controller.py   # H-inf robust control (DARE)
|   +-- static_mu_analysis.py      # Riccati feedback + static D-scaled mu bound
|   +-- nmpc_controller.py         # Nonlinear MPC (SQP, 20-step horizon)
|   +-- gain_scheduled_controller.py  # PID scheduled on operating regime
|   +-- sliding_mode_vertical.py   # Sliding-mode vertical stabilizer
|   +-- fault_tolerant_control.py  # Fault detection + degraded-mode operation
|   +-- fault_injector.py          # Fault categories + signal injection for tests
|   +-- free_boundary_tracking.py  # Kernel-coupled plasma boundary tracking
|   +-- safe_rl_controller.py      # Clipped policy gradient + MHD constraint costs
|   +-- scenario_scheduler.py      # Shot timeline + actuator scheduling
|   +-- closed_loop_scenario.py    # Bounded scheduler -> scenario simulator loop
|   +-- realtime_efit.py           # Streaming equilibrium reconstruction
|   +-- control_benchmark_suite.py # Standardised benchmark scenarios
|   +-- disruption_predictor.py    # ML disruption prediction + SPI
|   +-- tokamak_digital_twin.py    # Digital twin
|   +-- ...                        # 24 more (MPC, flight sim, HIL, ...)
+-- phase/             # Paper 27 Knm/UPDE phase dynamics (9 modules)
|   +-- kuramoto.py    #   Kuramoto-Sakaguchi step + order parameter
|   +-- knm.py         #   Paper 27 Knm coupling matrix builder
|   +-- upde.py        #   UPDE multi-layer solver
|   +-- lyapunov_guard.py          # Sliding-window stability monitor
|   +-- realtime_monitor.py        # Tick-by-tick UPDE + TrajectoryRecorder
|   +-- ws_phase_stream.py         # Async WebSocket live stream server
+-- cli.py             # Click CLI

scpn-control-rs/       # Rust workspace (5 crates)
+-- control-types/     # PlasmaState, EquilibriumConfig, ControlAction
+-- control-math/      # LIF neuron, Boris pusher, Kuramoto, upde_tick
+-- control-core/      # GS solver, transport, confinement scaling
+-- control-control/   # PID, MPC, H-inf, SNN controller
+-- control-python/    # PyO3 bindings (PyRealtimeMonitor, PySnnPool, ...)

tests/                 # 909 Python test files (generated inventory)
+-- mock_diiid.py      # Synthetic DIII-D shot generator (NOT real MDSplus data)
+-- test_e2e_phase_diiid.py  # E2E: shot-driven monitor + HDF5/NPZ export
+-- test_phase_kuramoto.py   # 50 Kuramoto/UPDE/Guard/Monitor tests
+-- test_rust_realtime_parity.py  # Rust PyRealtimeMonitor parity
+-- ...                # Full list tracked in docs/_generated/capability_manifest.json
```

## Paper 27 Phase Dynamics (Knm/UPDE Engine)

Implements the generalized Kuramoto-Sakaguchi mean-field model with exogenous
global field driver `ζ sin(Ψ − θ)`, per arXiv:2004.06344 and SCPN Paper 27. This
is an oscillator-model research surface, not a reactor feedback loop: no
reactor-signal identification, plant state, or actuator mapping is present.
Paper 27's 16 layers are abstract model indices. The separate
`plasma_knm.py` helper offers an illustrative eight-layer plasma-labelled
hierarchy, reduced ordered prefixes, and an explicit 16-layer refinement; it
does not identify those labels from reactor observations. A reactor-specific
mapping belongs in a released
[`scpn-phase-orchestrator`](https://github.com/anulum/scpn-phase-orchestrator)
domain-binding contract and must then be validated against a FUSION-owned
coupled plant and actuator model.

**Modules:** `src/scpn_control/phase/` (9 modules)

| Module | Purpose |
|--------|---------|
| `kuramoto.py` | Kuramoto-Sakaguchi step, order parameter R·e^{iΨ}, Lyapunov V/λ |
| `knm.py` | Paper 27 16×16 coupling matrix (exponential decay + calibration anchors) |
| `plasma_knm.py` | Distinct illustrative plasma-labelled 1–8/16 layer hierarchies |
| `upde.py` | UPDE multi-layer solver with PAC gating |
| `lyapunov_guard.py` | Sliding-window stability monitor (mirrors DIRECTOR_AI CoherenceScorer) |
| `realtime_monitor.py` | Tick-by-tick model snapshots + TrajectoryRecorder (HDF5/NPZ export) |
| `ws_phase_stream.py` | Async WebSocket server streaming R/V/λ per tick |

**Rust acceleration:** `upde_tick()` in `control-math` + `PyRealtimeMonitor` PyO3 binding.

**Historical phase-model visualisation** ([GIF](docs/phase_sync_live.gif)):

<p align="center">
  <video src="docs/phase_sync_live.mp4" autoplay loop muted playsinline width="100%">
    <img src="docs/phase_sync_live.gif" alt="Historical phase-model visualization — 16 layers × 50 osc, ζ=0.5" width="100%">
  </video>
</p>

> Retained historical media. The current seeded default model (500 ticks,
> 16 layers × 50 oscillators, ζ=0.5) gives R≈0.154 and V≈0.846; the earlier
> R=0.92, V→0 caption is not reproduced. Model guard PASS/HALT is a diagnostic.
> Generate a fresh GIF/MP4/JSON bundle with
> `python tools/generate_phase_video.py --output-dir phase-video`.
> Pillow and an actual H.264-capable FFmpeg are required; `--gif-only` explicitly
> selects GIF. Existing destinations refuse. See the [API contract](docs/api.md#phase-model-video).

**WebSocket live stream:**

The server and the client read the key of the stream from the same environment
variable. Enter one value of at least 16 bytes in both terminals; the shell does
not show it:

```bash
read -rs SCPN_PHASE_WS_API_KEY && export SCPN_PHASE_WS_API_KEY
```

```bash
# Terminal 1: start server (CLI)
pip install "scpn-control[dashboard,ws]"
scpn-control live --host 127.0.0.1 --port 8765 --zeta 0.5

# Remote exposure requires an API key and should use TLS.
scpn-control live --host 0.0.0.0 --port 8765 \
  --tls-cert phase.pem --tls-key phase-key.pem --require-tls

# Terminal 2: Streamlit WS client (live R/V/λ plots, guard status, control)
streamlit run examples/streamlit_ws_client.py --server.address 127.0.0.1

# Or embedded mode (server + client in one process, without a key)
streamlit run examples/streamlit_ws_client.py --server.address 127.0.0.1 -- --embedded
```

Everyone who can open the page reads the stream and sends commands with that key.
Without `--server.address` Streamlit listens on every network interface. For a
server elsewhere add `-- --ws-url wss://<host>:8765`; the client sends the key to
that address only, not to one that is typed into the page. The embedded server
takes no key, so every local user and process can read and command it.

**E2E test with mock DIII-D shot data:**

```bash
pytest tests/test_e2e_phase_diiid.py -v
```

## Dependencies

| Required | Optional |
|----------|----------|
| numpy >= 1.24 | sc-neurocore >= 3.8.0 (`pip install "scpn-control[neuro]"`) |
| scipy >= 1.10 | matplotlib (`pip install "scpn-control[viz]"`) |
| click >= 8.0 | streamlit (`pip install "scpn-control[dashboard]"`) |
| | torch (`pip install "scpn-control[ml]"`) |
| | ~~nengo~~ (removed — pure LIF+NEF engine, no external dependency) |
| | h5py (`pip install "scpn-control[hdf5]"`) |
| | websockets (`pip install "scpn-control[ws]"`) |
| | IMAS-Python (`pip install "scpn-control[imas]"`) |
| | OMAS (`pip install "scpn-control[omas]"`) |

## CLI

```bash
scpn-control demo --scenario combined --steps 1000   # SCPN loop + bounded integrated-scenario audit
scpn-control benchmark --n-bench 5000                 # PID vs SNN timing benchmark
scpn-control validate-rmse                            # Bounded RMSE report; unavailable lanes remain explicit
scpn-control validate-eped-reference --require-reference-artifacts --json-out  # EPED pedestal reference gate
scpn-control validate-marfe-reference --require-reference-artifacts --json-out # MARFE density-limit reference gate
scpn-control validate-ntm-reference --require-reference-artifacts --json-out   # NTM island-dynamics reference gate
scpn-control live --host 127.0.0.1 --port 8765 --zeta 0.5  # Real-time WS phase sync server, key in SCPN_PHASE_WS_API_KEY
scpn-control hil-test --shots-dir ...                 # HIL test campaign
```

## Benchmarks

Python micro-benchmark:

```bash
scpn-control benchmark --n-bench 5000 --json-out
```

Rust Criterion benchmarks:

```bash
cd scpn-control-rs
cargo bench --workspace
```

Benchmark docs: `docs/benchmarks.md`

## Dashboard

```bash
pip install "scpn-control[dashboard]"
streamlit run dashboard/control_dashboard.py
```

Six tabs: Trajectory Viewer, RMSE Dashboard, Timing Benchmark, Shot Replay,
Phase Sync Monitor (live R/V/λ plots), Benchmark Plots (interactive Vega).

### Streamlit Cloud

**Live dashboard:** [scpn-control.streamlit.app](https://scpn-control.streamlit.app)

The phase sync dashboard runs on Streamlit Cloud with embedded server mode
(no external WS server needed). Entry point: `streamlit_app.py`, which delegates
to the same `examples/streamlit_ws_client.py` dashboard used locally.

To deploy your own instance:

1. Fork to your GitHub
2. [share.streamlit.io](https://share.streamlit.io) > New app > select `streamlit_app.py`
3. Deploy (auto-starts embedded PhaseStreamServer)

## Rust Acceleration

The Rust crates link the system OpenBLAS, so install its development files first, where `pkg-config` can find them (Debian and Ubuntu: `sudo apt-get install libopenblas-dev`).

```bash
cd scpn-control-rs
cargo test --workspace --exclude scpn-control-rs

# Build Python bindings
cd crates/control-python
pip install maturin
maturin develop --release
cd ../../

# Verify
python -c "import importlib.util; from scpn_control.core._rust_compat import _rust_available; print(bool(importlib.util.find_spec('scpn_control_rs') and _rust_available()))"
```

The Rust backend provides PyO3 bindings for:

- `PyFusionKernel` -- Grad-Shafranov solver
- `PySnnPool` / `PySnnController` -- Spiking neural network pools
- `PyMpcController` -- Model Predictive Control
- `PyPlasma2D` -- Digital twin
- `PyTransportSolver` -- Chang-Hinton + Sauter bootstrap
- `PyRealtimeMonitor` -- Multi-layer Kuramoto UPDE tick (phase dynamics)
- SCPN kernels -- `dense_activations`, `marking_update`, `sample_firing`

## Citation

```bibtex
@software{sotek2026scpncontrol,
  title   = {SCPN Control: Neuro-Symbolic Stochastic Petri Net Controller},
  author  = {Sotek, Miroslav},
  year    = {2026},
  url     = {https://github.com/anulum/scpn-control},
  license = {AGPL-3.0-or-later}
}
```

## Release and PyPI

**Local publish script:**

```bash
# Dry run (build + check, no upload)
python tools/publish.py --dry-run

# Publish to TestPyPI
python tools/publish.py --target testpypi

# Bump version + publish to PyPI
python tools/publish.py --bump minor --target pypi --confirm
```

The local command reads the actual `project.version` from complete TOML metadata.
`--bump` changes only that field and preserves unrelated metadata and comments;
it accepts plain `major.minor.patch` versions. Reconcile `CITATION.cff`,
`.zenodo.json`, API/version documentation and release notes separately before a
release. `--dry-run` omits upload but still runs tests, replaces `dist`, builds
and checks distributions, and may change metadata when used with `--bump`.
`--skip-tests` omits only pytest. A later failure does not undo a version bump.
PyPI upload requires `--confirm`; unknown direct API targets refuse before
artifact inspection or process launch.

**CI workflow** (tag-triggered trusted publishing):

```bash
git tag v0.25.0
git push --tags
# → .github/workflows/publish-pypi.yml runs automatically
```

## Limitations & Honest Scope

> These are not future roadmap items — they are current architectural
> constraints that users must understand.

The focused [known-limitations record](docs/known_limitations.md) preserves the
current disruption-risk boundary and resolved implementation history without
exposing an operational task queue.

- **No facility deployment**: DIII-D replay evidence is limited to immutable
  synthetic repository fixtures with manifest checksums. These fixtures exercise
  data-plumbing and control-path contracts only, not public physics evidence. No
  live MDSplus, no measured DIII-D replay, no experimental control-room replay,
  and no real-world validation.
- **No peer-reviewed fusion-control publication yet**: Paper 27 is public as
  a project manuscript, and arXiv:2004.06344 is a related
  Kuramoto-Sakaguchi finite-size reference, but this repository still needs a
  dedicated peer-reviewed fusion-control software paper for the current stack.
- **Not a production PCS**: Alpha-stage research software. CODAC/EPICS support
  and WebSocket control-stream support are research adapters and
  evidence-admission contracts, not a certified ITER plant deployment. No
  safety certification and no real hardware deployment.
- **Formal verification is bounded, model-level evidence**: The repository
  includes Petri-net reachability, temporal-logic, Z3-backed, certificate-bundle,
  and Lean-proved-model paths, all over the compiled Petri-net skeleton plus
  runtime contract assertions. Those reports are bounded software evidence — not
  verification of the controller code or the physics, and not facility safety
  certification.
- **Benchmark comparisons are not apples-to-apples**: The ~5 µs figure is the
  integrated control cycle on a loopback-UDP campaign, not a fielded plant loop.
  DIII-D PCS timings include I/O, diagnostics, and actuator commands over real
  hardware. A fair comparison requires equivalent end-to-end measurement on
  comparable hardware. Publish E2E control-latency evidence with
  `benchmarks/e2e_control_latency.py --output-json ... --target-hardware-id ...
  --target-hardware-class ... --rt-kernel ...`; admitted reports must be
  schema-versioned and digest-bound, and unqualified local runs do not support
  hardware-in-the-loop real-time claims.
- **Equilibrium solver**: Two variants exist: stable fixed-boundary GS, plus an
  experimental free-boundary external-coil scaffold. The free-boundary path is
  not yet sufficient for full shape control, X-point geometry, or divertor
  configuration. No stellarator geometry.
- **Transport and GK**: 1.5D flux-surface-averaged transport and nonlinear
  delta-f GK research surfaces exist. Native TGLF-like approximations and
  nonlinear solvers remain bounded local models until cross-validated against
  production TGLF, GENE, GS2, CGYRO, QuaLiKiz, or documented public references
  on identical equilibria.
- **Disruption predictor**: Default score is a deterministic fixed-weight
  heuristic with synthetic sanity checks only. Optional Transformer training uses
  synthetic shots. Not validated on experimental disruption databases. The
  legacy FAIR-MAST campaign is now covered by a
  [digest-bound reconciliation gate](docs/mast_campaign_reconciliation.md),
  which verifies the preserved inventory while keeping reuse, training,
  scientific, facility, and control claims blocked. The current Mirnov
  candidate is separately protected by a
  [dB/dt source-authority gate](docs/mast_dbdt_authority.md), so the unresolved
  `T` versus `Tesla/sec` source cannot be differentiated zero or two times by
  assumption.
- **GPU equilibrium evidence is not matched**: EFIT-AI/P-EFIT literature reports
  named accelerator reconstruction work. SCPN's JAX equilibrium paths can
  dispatch to a GPU when available, but there is no admitted identical-input,
  full-output, named-hardware comparison against that lineage. Public MAST EFM
  evidence therefore remains fail closed for predictive EFIT/P-EFIT claims.
- **Rust acceleration is optional**: Pure-Python fallbacks remain available.
  Side-by-side repository reports are backend-specific engineering evidence;
  they do not establish a hardware-neutral speed ratio.

## Support the Project

**scpn-control** is open-source (AGPL-3.0-or-later | commercial license available).
Compute, validation data, and technical review support are welcome. See the
GitHub Pages [compute and validation collaboration guide](https://anulum.github.io/scpn-control/compute_validation_financing/)
for reviewable dataset, external-code, training, hardware, and facility-replay
evidence interfaces.

| | | |
|---|---|---|
| [Sponsor via Stripe](https://buy.stripe.com/4gM00kbiMdjAberaYz5J601) | [Donate via PayPal](https://www.paypal.com/donate?hosted_button_id=4X5F6DNT934HY) | [Pay via TWINT](https://go.twint.ch/1/e/tw?tw=acq.lJTAypb8SL2s8vPg7fL0ubi2C220ajOH0BEQn1aKfEJIiIakLpt8jlEv8XdQ9tCp.) |

Bank transfer or crypto settlement is handled by written invoice or customer
portal request; payment coordinates are not published in repository docs.

Licences on enquiry, donations and sponsorship: [docs/pricing.md](docs/pricing.md)

## Authors

- **Miroslav Sotek** — ANULUM CH & LI — [ORCID](https://orcid.org/0009-0009-3560-0851)

## License

- Concepts: Copyright 1996-2026
- Code: Copyright 2020-2026
- License: AGPL-3.0-or-later

Commercial licensing available — contact protoscience@anulum.li.

Neural-transport reference declarations expose input-protected report writing,
exact QLKNN schema checks and authored CLI refusal; see the
[validation guide](docs/validation.md) for persistence and admission limits.

Stored Miller reference comparisons use metre Jacobians and reciprocal metric
units, bind exact input bytes and protect them
when writing reports; the [validation guide](docs/validation.md) documents
fixed numerical tolerances and bounded-local admission.

Species/operator reference reports also bind one inspected file and protect it
when writing. The [validation guide](docs/validation.md) describes original
coercion domains, corrected coefficient units and bounded collision admission.

Stored neural-turbulence declarations retain gyroBohm units and inclusive
critical-gradient bounds. Protected report persistence and the distinction
between declared metrics and independent validation are documented in the
[validation guide](docs/validation.md).

Stored SOC declarations also have protected report persistence. Their lattice
and learning metadata are inspected without running a simulation or training
a policy; the validation guide describes the runtime boundary.

Stored ELM crash and RMP declarations retain their original scalar domains and
body consistency checks, with protected report persistence. The validation
guide describes their lexical URI policy and measured-comparison boundary.

Current and deprecated static-mu reference entrypoints share protected reports.
Their declared bounds describe static zero-frequency analysis; independent
validated claims require a separate comparison contract.

<p align="center">
  <a href="https://www.anulum.li">
    <img src="docs/assets/protoscience_logo.png" height="44" alt="PROTOSCIENCE">
  </a>
  <br><br>
  <a href="https://www.anulum.li">
    <img src="docs/assets/anulum_logo.png" height="70" alt="ANULUM">
  </a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.anulum.li">
    <img src="docs/assets/fortis_studio_logo.png" height="70" alt="Fortis Studio">
  </a>
  <br>
  <em>Developed by <a href="https://www.anulum.li">ANULUM</a> / Fortis Studio under PROTOSCIENCE</em>
</p>

## Text and data mining reservation

The rightsholder, Miroslav Šotek (ANULUM), expressly reserves the use of the
works in this repository for text and data mining, including the collection of
this content for, and its use in, training, fine-tuning or evaluating machine
learning and artificial intelligence models, in accordance with Article 4(3) of
Directive (EU) 2019/790 and the national provisions transposing it.

No permission for such use has been granted beyond what the licence in
`LICENSE` grants. This reservation does not change that licence: uses the
licence permits remain permitted on its terms, including its attribution and
share-alike conditions.

Reservation made on 2026-10-19. Requests for permission: contact the
rightsholder through the contact listed in this repository.
