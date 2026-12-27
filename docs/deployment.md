# Deployment Guide

This guide describes how to deploy `scpn-control` in various environments,
from local Docker containers to HPC clusters and real-time control systems.

## 1. Docker (Python-only, CPU)

For standard simulations and development without specialized hardware.

**Dockerfile Example:**

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY . /app

RUN pip install --no-cache-dir .
RUN pip install --no-cache-dir matplotlib scipy

CMD ["python", "examples/digital_twin_demo.py"]
```

## 2. Docker GPU (CUDA + JAX)

For high-performance ensemble runs and gradient-based optimization.
The `cuda13` extra of JAX brings the CUDA libraries as wheels for Linux. The
host needs an NVIDIA driver of release 580 or later and a container runtime that
passes the GPU through. For a GPU older than the Turing generation use
`jax[cuda12]`.

**Dockerfile Example:**

```dockerfile
FROM python:3.12-slim

WORKDIR /app
COPY . /app

RUN pip install --no-cache-dir . "jax[cuda13]"

ENV JAX_PLATFORM_NAME=gpu
CMD ["python", "tools/run_recorded_benchmark.py", "--family", "transport", \
     "--artifact", "report=validation/reports/transport_benchmark.json", \
     "--artifact", "markdown=validation/reports/transport_benchmark.md", \
     "--", "python", "validation/benchmark_transport.py"]
```

`.dockerignore` keeps `validation/`, which holds this campaign, out of the image.
Save the example as `Dockerfile.gpu` and run the image on the checkout itself:

```bash
docker build -f Dockerfile.gpu -t scpn-control-gpu .
docker run --rm --gpus all -v "$PWD":/app scpn-control-gpu
```

## 3. HPC / SLURM

Template for running a recorded campaign on a cluster. Submit it from the root of
a source checkout whose `venv` holds the package.

**batch_job.slurm:**

```bash
#!/bin/bash
#SBATCH --job-name=scpn_transport
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00

module load python/3.11
source venv/bin/activate

python tools/run_recorded_benchmark.py \
  --family transport \
  --artifact report=validation/reports/transport_benchmark.json \
  --artifact markdown=validation/reports/transport_benchmark.md \
  -- python validation/benchmark_transport.py
```

## 4. Native execution mode (Rust + PyO3)

Use the native bridge when timing or formal-runtime ownership matters. Python
loads configuration and campaign parameters; the fused Rust/PyO3 data plane owns
the hot loop, transport publisher, formal-mode telemetry, and optional AOT
certificate monitor.

Build the editable extension from the PyO3 crate:

The Rust crates link the system OpenBLAS, so install its development files first, where `pkg-config` can find them (Debian and Ubuntu: `sudo apt-get install libopenblas-dev`).

```bash
python -m pip install maturin
cd scpn-control-rs/crates/control-python
maturin develop --release
```

Then compare Python and native execution at the same campaign boundary:

```bash
cd ../../..
PYTHONPATH=src python tools/run_recorded_benchmark.py \
  --family native-handoff \
  --artifact report=validation/reports/native_handoff_comparison.json \
  --artifact markdown=validation/reports/native_handoff_comparison.md \
  -- python scripts/benchmark_native_handoff.py \
  --steps 5000 \
  --tick-interval-s 0.0001 \
  --transport-backend std \
  --json-out validation/reports/native_handoff_comparison.json \
  --markdown-out validation/reports/native_handoff_comparison.md
```

For production timing claims, run on isolated cores with recorded host load, CPU
governor/frequency context, runtime versions, and concurrent-job status.
Workstation reports without that metadata are local-regression evidence only.

## 5. WebSocket Monitoring

Deploy the real-time monitoring dashboard for live telemetry.

1. **Start Stream Server**:
    The server reads its key, at least 16 bytes, from the environment. The shell
    does not show what you enter:

    ```bash
    read -rs SCPN_PHASE_WS_API_KEY && export SCPN_PHASE_WS_API_KEY
    ```

    ```bash
    pip install "scpn-control[dashboard,ws]"
    python -m scpn_control.phase.ws_phase_stream --host 127.0.0.1 --port 8765
    ```

2. **Look at the stream**:
    `examples/streamlit_ws_client.py` plots the stream. Enter the same key with
    the first command above in a second terminal of the same host, then:

    ```bash
    streamlit run examples/streamlit_ws_client.py --server.address 127.0.0.1
    ```

    Everyone who can open the page reads the stream and sends commands with that
    key. Without `--server.address` Streamlit listens on every network interface.
    The client sends the key only to the address given with `-- --ws-url`, by
    default `ws://localhost:8765`. With `-- --embedded` it starts a server of its
    own on the loopback address, which takes no key: every local user and process
    can read and command that one.

3. **Remote Exposure Requirements**:
    The stream requires `SCPN_PHASE_WS_API_KEY` or `--api-key` unless an
    operator deliberately starts a local development server with
    `--allow-unauthenticated-clients`.  Clients must send that key with
    `Authorization: Bearer <key>` or `X-SCPN-API-Key`; query-string token
    authentication is disabled unless `--allow-query-token-auth` is explicitly
    supplied.  Use `--tls-cert`, `--tls-key`, and `--require-tls` for `wss://`
    transport when the stream crosses a host boundary.  Plaintext non-loopback
    binds are rejected unless an isolated lab deployment explicitly supplies
    `--allow-insecure-remote`.  Command frames are capped by
    `--max-payload-bytes` (`65536` bytes by default) and accepted commands are
    rate-limited per connection.  Browser clients with an `Origin` header are
    rejected unless that origin is explicitly listed with `--allowed-origin`.
    Deployments can reduce command authority with repeated `--allowed-action`
    options, for example allowing `set_psi` while denying `reset` and `stop`.

## 6. Integration with IMAS

Install the real IMAS-Python backend with `scpn-control[imas]`. The caller owns
the URI, open mode, authentication, Data Dictionary version, and DBEntry
lifecycle; SCPN-CONTROL owns only validated conversion to its neutral solver
contract.

```python
import imas

from scpn_control.core.imas_adapter import read_imas_entry, write_imas_entry

uri = "/operator-owned/path/equilibrium.nc"

with imas.DBEntry(uri, "r", dd_version="4.1.1") as entry:
    snapshot = read_imas_entry(entry, occurrence=0, time_index=0)

with imas.DBEntry("output.nc", "w", dd_version="4.1.1") as entry:
    write_imas_entry(entry, snapshot, occurrence=0)
```

For an in-memory OMAS workflow, install `scpn-control[omas]` and pass a real
ODS. OMAS 0.x is deliberately restricted to its bundled Data Dictionary v3
schema; DD v4 exchange uses IMAS-Python.

```python
from scpn_control.core.imas_adapter import (
    export_omas_equilibrium,
    import_omas_equilibrium,
)

ods = export_omas_equilibrium(snapshot)
recovered = import_omas_equilibrium(ods)
```

Both adapters preserve COCOS and array-orientation semantics, reject time-index
gaps and schema mismatches, and never substitute ITER parameters for missing
machine metadata. These round trips establish software interoperability, not
facility connectivity or validation.

## Deployment boundary and approval route

This guide is a technical deployment map, not a facility certification manual.

Use this sequence for a safe rollout:

1. Start with containerized or local simulations to validate command wiring.
2. Move to native execution only for timing-sensitive loops.
3. Record host/core isolation metadata for any hard real-time claim.
4. Keep proof, benchmark, and runtime evidence in matching validators before
   proposing production timing claims.

The same configuration can be technically correct but claim-insufficient for
facility integration if the environment metadata and admission artifacts are
absent.

## Deployment by stakeholder role

This section helps teams decide which deployment path to run first for their
decision context.

### Research teams and model iteration

Use containerized or local Python-only runs for:

- fast algorithm comparison,
- configuration debugging,
- dataset-driven sensitivity work,
- pre-merger evidence generation inside `validation/`.

For this path, the goal is reproducibility and bounded local evidence, not
plant timing.

### Timing-sensitive control experiments

Use the native Rust/PyO3 path when the team needs:

- consistent microsecond-level compute ownership,
- explicit hot-path boundaries (`PyO3` compiled extension),
- reproducible formal-verification mode switching (`async_drop`, `sync_stride`,
  `aot_certificate`),
- deterministic packet publication behavior.

Use the native benchmark scripts from this repository and keep host metadata in
the report (`core` usage, governor mode, concurrent load tags).

### Integration and review

Use container + Rust + validation artifacts before external sharing with reviewers
or safety teams. For this context, each report should include:

- command transcript,
- report and manifest hashes,
- admission mode,
- declared claim boundary,
- and the exact deployment gate that admits the result.

Treat these artifacts as part of the release evidence bundle, not as optional
appendices.

## Practical use and scope

Use this page to align deployment mode with runtime assumptions.

- Read the environment matrix before selecting transport, scheduling, and hardware assumptions.
- Do not use a Python-only path for hard real-time PCS claims.
- Confirm security, admission, and benchmark evidence after deployment choices are set.
