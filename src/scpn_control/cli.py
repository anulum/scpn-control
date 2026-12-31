# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — CLI Entry Point

"""
CLI for scpn-control.

Usage::

    scpn-control demo --scenario combined --steps 1000
    scpn-control benchmark --n-bench 5000
    scpn-control validate
    scpn-control validate-manifest real_manifest.json --json-out
    scpn-control validate-data-manifests --json-out
    scpn-control validate-release-evidence artifacts/release_evidence_report.json --json-out
    scpn-control validate-physics-traceability --json-out
    scpn-control validate-gk-geometry-reference --json-out
    scpn-control validate-gk-species-reference --json-out
    scpn-control validate-jax-gk-parity --require-parity-artifacts --json-out
    scpn-control validate-gk-ood-calibration --require-campaign-artifacts --json-out
    scpn-control validate-gk-interface-artifacts --require-interface-artifacts --json-out
    scpn-control validate-blob-transport-reference --require-reference-artifacts --json-out
    scpn-control validate-elm-reference --require-reference-artifacts --json-out
    scpn-control validate-eped-reference --require-reference-artifacts --json-out
    scpn-control validate-marfe-reference --require-reference-artifacts --json-out
    scpn-control validate-ntm-reference --require-reference-artifacts --json-out
    scpn-control validate-neural-equilibrium-reference --require-reference-artifacts --json-out
    scpn-control validate-neural-transport-reference --require-reference-artifacts --json-out
    scpn-control validate-neural-turbulence-reference --require-reference-artifacts --json-out
    scpn-control validate-orbit-reference --require-reference-artifacts --json-out
    scpn-control validate-uncertainty-reference --require-reference-artifacts --json-out
    scpn-control validate-vmec-reference --require-reference-artifacts --json-out
    scpn-control validate-rzip-reference --require-reference-artifacts --json-out
    scpn-control validate-density-reference --require-reference-artifacts --json-out
    scpn-control validate-burn-reference --require-reference-artifacts --json-out
    scpn-control validate-volt-second-reference --require-reference-artifacts --json-out
    scpn-control validate-current-drive-reference --require-reference-artifacts --json-out
    scpn-control validate-static-mu-analysis-reference --require-reference-artifacts --json-out
    scpn-control validate-free-boundary-reference --require-reference-artifacts --json-out
    scpn-control validate-disruption-reference --require-reference-artifacts --json-out
    scpn-control validate-digital-twin-reference --require-reference-artifacts --json-out
    scpn-control validate-soc-reference --require-reference-artifacts --json-out
    scpn-control acquire-mdsplus-shot --spec-json validation/reference_data/diiid/acquisition_specs/shot_163303_mdsplus.json
    scpn-control live --port 8765 --zeta 0.5
    scpn-control hil-test --shots-dir validation/reference_data/diiid/disruption_shots
    scpn-control run-hardware-campaign --neurons 64 --core-snn 1 --core-z3 2 --core-net 3 --core-hb 4
"""

from __future__ import annotations

import json
import logging
import statistics
import sys
import time
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Mapping, cast

import click
import numpy as np

from scpn_control._json_text import finite_or_null
from scpn_control.cli_evidence_validators import EVIDENCE_VALIDATOR_COMMANDS
from scpn_control.cli_reference_validators import REFERENCE_VALIDATOR_COMMANDS

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _put_checkout_on_import_path() -> None:
    """Make a source checkout's ``validation`` package importable for this command run.

    The validation commands import ``validation.*`` from the checkout. In a
    source checkout ``_REPO_ROOT`` holds that package and is put first on the
    import path once. For an installed wheel ``_REPO_ROOT`` is the
    interpreter's library directory, which holds no ``validation`` package and
    is left alone. Importing this module changes nothing; the CLI group calls
    this when a command runs.
    """
    if (_REPO_ROOT / "validation" / "__init__.py").is_file() and str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))


try:
    _VERSION = version("scpn-control")
except PackageNotFoundError:
    _VERSION = "0.0.0.dev"

if TYPE_CHECKING:
    from scpn_control.core.mdsplus_acquisition import MDSplusSignalSpec

_LOGGER = logging.getLogger("SCPN.Control.CLI")


def _coerce_float(name: str, value: str | None) -> float | None:
    """Return ``value`` as a float, ``None`` unchanged; refuse other text as a CLI error."""
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise click.ClickException(f"invalid float for {name}: {value!r}") from exc


def _emit_campaign_result(summary: dict[str, object], *, json_out: bool) -> None:
    """Print the campaign summary as JSON or as a short text report."""
    if json_out:
        click.echo(json.dumps(finite_or_null(summary), indent=2, allow_nan=False))
    else:
        click.echo(f"Hardware campaign completed: {summary.get('status', 'unknown')}")
        if "execution" in summary:
            execution = summary["execution"]
            if isinstance(execution, dict):
                click.echo(
                    "Execution: "
                    f"mode={execution.get('mode')} "
                    f"targets=(r={summary.get('target_r')}, z={summary.get('target_z')}) "
                    f"steps={summary.get('steps')} "
                    f"elapsed_s={summary.get('elapsed_s')}"
                )
        native_summary = summary.get("native")
        if isinstance(native_summary, dict):
            click.echo(f"Native summary keys: {sorted(native_summary.keys())}")
        runtime_admission = summary.get("runtime_admission")
        if isinstance(runtime_admission, dict):
            click.echo(
                "Runtime admission: "
                f"{runtime_admission.get('status')} "
                f"production_claim_allowed={runtime_admission.get('production_claim_allowed')}"
            )
        if summary.get("status") != "normal":
            click.echo(f"Anomaly details: status={summary.get('status')}", err=True)


# Inclusive upper bounds on options that size work, memory or sockets. A value
# past its bound is refused before any work starts.
_MAX_DEMO_STEPS = 1_000_000
_MAX_BENCHMARK_ITERATIONS = 10_000_000
_MAX_NEURONS = 65_536
_MAX_PORT = 65_535
_MAX_QUEUE = 4_096
_MAX_CAMPAIGN_STEPS = 100_000_000
_MAX_FORMAL_DEPTH = 64
_MAX_FORMAL_MARKING = 1_000_000
_MAX_LAYERS = 1_024
_MAX_OSCILLATORS_PER_LAYER = 100_000


@click.group()
@click.version_option(version=_VERSION, prog_name="scpn-control")
def main() -> None:
    """SCPN Control — Neuro-symbolic Stochastic Petri Net controller."""
    _put_checkout_on_import_path()


@main.command()
@click.option("--scenario", default="combined", type=click.Choice(["pid", "snn", "combined"]))
@click.option("--steps", default=1000, type=click.IntRange(max=_MAX_DEMO_STEPS), help="Simulation time steps")
@click.option("--json-out", is_flag=True, help="Emit JSON instead of text")
def demo(scenario: str, steps: int, json_out: bool) -> None:
    """Run a closed-loop control demo."""
    from scpn_control.scpn.compiler import FusionCompiler
    from scpn_control.scpn.contracts import ControlScales, ControlTargets, FeatureAxisSpec
    from scpn_control.scpn.controller import NeuroSymbolicController
    from scpn_control.scpn.structure import StochasticPetriNet

    # Build a simple control Petri Net
    net = StochasticPetriNet()
    # Observation places (axis-based error mapping)
    net.add_place("x_err_pos", initial_tokens=0.0)  # idx 0
    net.add_place("x_err_neg", initial_tokens=0.0)  # idx 1
    # Action places
    net.add_place("a_ctrl_pos", initial_tokens=0.0)  # idx 2
    net.add_place("a_ctrl_neg", initial_tokens=0.0)  # idx 3

    # Logic: if error is positive, fire positive control
    net.add_transition("t_pos", threshold=0.01)
    net.add_arc("x_err_pos", "t_pos", weight=0.1)
    net.add_arc("t_pos", "a_ctrl_pos", weight=0.1)

    # Logic: if error is negative, fire negative control
    net.add_transition("t_neg", threshold=0.01)
    net.add_arc("x_err_neg", "t_neg", weight=0.1)
    net.add_arc("t_neg", "a_ctrl_neg", weight=0.1)

    compiler = FusionCompiler()
    compiled = compiler.compile(net)

    # Create the controller with mapping
    artifact = compiled.export_artifact(
        name="demo_controller",
        injection_config=[
            {"place_id": 0, "source": "x_err_pos", "scale": 1.0, "offset": 0.0, "clamp_0_1": True},
            {"place_id": 1, "source": "x_err_neg", "scale": 1.0, "offset": 0.0, "clamp_0_1": True},
        ],
        readout_config={
            "actions": [{"name": "ctrl", "pos_place": 2, "neg_place": 3}],
            "gains": [0.2],
            "abs_max": [1.0],
        },
    )

    # Map a generic 'error' feature to our places
    feat_axes = [
        FeatureAxisSpec(
            obs_key="err",
            target=1.0,  # target state
            scale=1.0,
            pos_key="x_err_pos",
            neg_key="x_err_neg",
        )
    ]

    controller = NeuroSymbolicController(
        artifact,
        seed_base=42,
        targets=ControlTargets(R_target_m=1.0, Z_target_m=0.0),
        scales=ControlScales(R_scale_m=1.0, Z_scale_m=1.0),
        feature_axes=feat_axes,
        allow_runtime_backend_fallback=True,
        allow_legacy_runtime_backend_fallback=True,
        sc_binary_margin=0.0,
    )

    rng = np.random.default_rng(42)
    target = 1.0
    state = 0.5
    trajectory = []

    for step in range(steps):
        # The controller internal logic:
        # 1. Takes 'err' observation
        # 2. Subtracts target (1.0) -> if state is 0.5, err_val is 0.5.
        #    Wait, obs is usually the measured value.
        #    Controller computes: feature_err = target - measurement

        obs = {"err": float(state)}
        actions = controller.step(obs, step)
        action = float(cast(Mapping[str, float], actions).get("ctrl", 0.0))

        if scenario == "pid":
            # Override with PID for comparison
            action = 0.1 * (target - state) + 0.01 * rng.standard_normal()
        elif scenario == "combined":
            action += 0.05 * (target - state)

        state += action
        state = np.clip(state, 0.0, 2.0)
        error = target - state
        trajectory.append({"step": step, "state": float(state), "error": float(error)})

    final_error = abs(trajectory[-1]["error"])
    result: dict[str, object] = {
        "scenario": scenario,
        "steps": steps,
        "final_state": trajectory[-1]["state"],
        "final_error": final_error,
        "converged": final_error < 0.05,
        "net_places": net.n_places,
        "net_transitions": net.n_transitions,
        "compiled_neurons": compiled.n_neurons if hasattr(compiled, "n_neurons") else "N/A",
    }
    if scenario == "combined":
        from scpn_control.control.closed_loop_scenario import (
            closed_loop_scenario_result_to_dict,
            run_integrated_scenario_closed_loop,
        )

        closed_loop = run_integrated_scenario_closed_loop(max_steps=min(max(1, steps), 5))
        result["integrated_scenario_closed_loop"] = closed_loop_scenario_result_to_dict(closed_loop)

    if json_out:
        click.echo(json.dumps(finite_or_null(result), indent=2, allow_nan=False))
    else:
        click.echo(f"Scenario: {scenario}")
        click.echo(f"Steps: {steps}")
        click.echo(f"Final state: {float(cast(float, result['final_state'])):.4f}")
        click.echo(f"Final error: {float(cast(float, result['final_error'])):.4f}")
        click.echo(f"Converged: {result['converged']}")
        if scenario == "combined":
            closed_loop_summary = cast(dict[str, object], result["integrated_scenario_closed_loop"])
            click.echo(
                "Integrated scenario closed loop: "
                f"steps={len(cast(list[object], closed_loop_summary['steps']))} "
                f"audit_passed={cast(dict[str, object], closed_loop_summary['coupling_audit'])['passed']}"
            )


@main.command()
@click.option(
    "--n-bench",
    default=5000,
    type=click.IntRange(min=1, max=_MAX_BENCHMARK_ITERATIONS),
    help="Number of benchmark iterations",
)
@click.option(
    "--n-warmup",
    default=100,
    type=click.IntRange(max=_MAX_BENCHMARK_ITERATIONS),
    help="Warm-up iterations excluded from timing",
)
@click.option("--json-out", is_flag=True, help="Emit JSON")
def benchmark(n_bench: int, n_warmup: int, json_out: bool) -> None:
    """Benchmark PID versus SNN control-step latency.

    A warm-up phase is executed but excluded from timing to isolate steady-state
    micro-benchmark behavior from cold-start effects (JIT, allocator, cache, init).
    """
    kp, ki, kd = 1.0, 0.1, 0.01
    integral, prev_error = 0.0, 0.0
    n_neurons = 50
    v = np.zeros(n_neurons)
    threshold = 1.0
    decay = 0.9

    def _run_benchmark(iterations: int, op: Callable[[], None]) -> list[float]:
        """Time ``iterations`` calls of ``op`` and return each duration in nanoseconds."""
        timings_ns: list[float] = []
        for _ in range(iterations):
            t0 = time.perf_counter_ns()
            op()
            timings_ns.append(time.perf_counter_ns() - t0)
        return timings_ns

    def _percentile(sorted_values: list[float], frac: float) -> float:
        """Return the nearest-rank ``frac`` percentile of already sorted values.

        ``--n-bench`` is at least 1, so the sample is never empty, and the callers
        pass ``frac`` below 1, so ``int(len(sorted_values) * frac)`` is a valid index.
        """
        return float(sorted_values[int(len(sorted_values) * frac)]) / 1000.0

    def pid_step() -> None:
        """Advance the PID reference controller by one step on a random error."""
        nonlocal integral, prev_error
        error = np.random.randn()
        integral += error
        derivative = error - prev_error
        _ = kp * error + ki * integral + kd * derivative
        prev_error = error

    def snn_step() -> None:
        """Advance the leaky integrate-and-fire reference layer by one step on a random error."""
        nonlocal v
        error = np.random.randn()
        v[:] = v * decay + error * np.random.randn(n_neurons) * 0.1
        spikes = v > threshold
        v[spikes] = 0.0
        _ = np.mean(spikes.astype(float))

    # Warm-up phase: compile/freeze hot paths before timing.
    for _ in range(n_warmup):
        pid_step()
        snn_step()

    pid_ns = _run_benchmark(n_bench, pid_step)
    snn_ns = _run_benchmark(n_bench, snn_step)

    pid_sorted = sorted(pid_ns)
    snn_sorted = sorted(snn_ns)

    pid_mean_us = statistics.mean(pid_ns) / 1000.0
    snn_mean_us = statistics.mean(snn_ns) / 1000.0
    pid_p50_us = statistics.median(pid_ns) / 1000.0
    snn_p50_us = statistics.median(snn_ns) / 1000.0
    pid_p95_us = _percentile(pid_sorted, 0.95)
    snn_p95_us = _percentile(snn_sorted, 0.95)
    pid_p99_us = _percentile(pid_sorted, 0.99)
    snn_p99_us = _percentile(snn_sorted, 0.99)

    result = {
        "n_bench": n_bench,
        "n_warmup": n_warmup,
        "pid_us_per_step": round(pid_mean_us, 2),
        "pid_p50_us": round(pid_p50_us, 2),
        "pid_p95_us": round(pid_p95_us, 2),
        "pid_p99_us": round(pid_p99_us, 2),
        "snn_us_per_step": round(snn_mean_us, 2),
        "snn_p50_us": round(snn_p50_us, 2),
        "snn_p95_us": round(snn_p95_us, 2),
        "snn_p99_us": round(snn_p99_us, 2),
        "speedup_ratio": round(pid_mean_us / max(snn_mean_us, 1e-9), 2),
    }

    if json_out:
        click.echo(json.dumps(finite_or_null(result), indent=2, allow_nan=False))
    else:
        click.echo(f"Benchmarked steps: {n_bench} (warmup: {n_warmup})")
        click.echo(f"PID: {result['pid_us_per_step']} us/step")
        click.echo(f"PID p50/p95/p99: {result['pid_p50_us']} / {result['pid_p95_us']} / {result['pid_p99_us']} us")
        click.echo(f"SNN: {result['snn_us_per_step']} us/step")
        click.echo(f"SNN p50/p95/p99: {result['snn_p50_us']} / {result['snn_p95_us']} / {result['snn_p99_us']} us")
        click.echo(f"Ratio: {result['speedup_ratio']}x")


@main.command(name="run-hardware-campaign")
@click.option(
    "--neurons",
    default=64,
    type=click.IntRange(max=_MAX_NEURONS),
    help="Neuro core neuron count used by native controller",
)
@click.option("--seed", default=7, type=int, help="Native controller seed")
@click.option("--state-init-r", default=None, type=float, help="Initial major radius [m]")
@click.option("--state-init-z", default=None, type=float, help="Initial vertical position [m]")
@click.option("--plant-gain", default=0.0, type=float, help="Plant gain used by hybrid fallback")
@click.option("--target-r", default=6.2, type=float, help="Primary ACADOS/NSC target radius")
@click.option("--target-z", default=0.0, type=float, help="Primary ACADOS/NSC target vertical position")
@click.option("--beta-n-limit", default=2.5, type=float, help="Normalized beta limit")
@click.option("--itpa-cgb", default=None, type=str, help="Optional override for c_gB")
@click.option("--itpa-path", default=None, type=click.Path(exists=True, dir_okay=False), help="ITPA gyro-Bohm JSON")
@click.option(
    "--kuramoto-weights",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="JSON file with Kuramoto weights",
)
@click.option("--transport-endpoint", default="239.0.0.1", help="UDP destination address")
@click.option("--transport-port", default=5555, type=click.IntRange(max=_MAX_PORT), help="UDP destination port")
@click.option("--transport-ttl", default=1, type=int, help="UDP TTL / multicast hop count")
@click.option(
    "--transport-max-queue", default=4, type=click.IntRange(max=_MAX_QUEUE), help="Max unprocessed outbound frames"
)
@click.option("--transport-backend", default="std", help="Transport backend (std / io-uring)")
@click.option(
    "--execution-backend",
    default="auto",
    type=click.Choice(["auto", "native", "python"], case_sensitive=False),
    help="Execution backend (auto / native / python)",
)
@click.option(
    "--heartbeat-port",
    default=0,
    type=click.IntRange(max=_MAX_PORT),
    help="Authenticated transport-liveness heartbeat listen port",
)
@click.option("--heartbeat-timeout-ms", default=3, type=int, help="Heartbeat timeout threshold (ms)")
@click.option("--core-snn", default=1, type=int, help="Core pinned to SNN execution")
@click.option("--core-z3", default=2, type=int, help="Core pinned to Z3 verification")
@click.option("--core-net", default=3, type=int, help="Core pinned to UDP publisher")
@click.option("--core-hb", default=4, type=int, help="Core pinned to heartbeat monitor")
@click.option(
    "--steps", default=None, type=click.IntRange(max=_MAX_CAMPAIGN_STEPS), help="Exact number of control iterations"
)
@click.option("--runtime-s", default=None, type=float, help="Alternative run horizon in seconds")
@click.option("--tick-interval-s", default=0.001, type=float, help="Control tick interval")
@click.option(
    "--pacing-mode",
    default="sleep",
    type=click.Choice(["sleep", "spin"], case_sensitive=False),
    help="Native pacing mode; spin busy-waits instead of yielding to the OS scheduler",
)
@click.option(
    "--runtime-admission-policy",
    default="warn",
    type=click.Choice(["off", "warn", "require"], case_sensitive=False),
    help="PREEMPT_RT/core-affinity admission policy before campaign execution",
)
@click.option("--max-publish-failures", default=None, type=int, help="Python fallback publish fail tolerance")
@click.option(
    "--formal-mode",
    default="async_drop",
    type=click.Choice(
        ["disabled", "async_drop", "sync_stride", "aot_certificate"],
        case_sensitive=False,
    ),
    help="Native formal verification mode",
)
@click.option("--formal-stride", default=30, type=int, help="Formal verification dispatch stride")
@click.option(
    "--formal-depth", default=4, type=click.IntRange(max=_MAX_FORMAL_DEPTH), help="Bounded Z3 verification depth"
)
@click.option(
    "--formal-max-marking",
    default=100,
    type=click.IntRange(max=_MAX_FORMAL_MARKING),
    help="Formal marking safety bound",
)
@click.option(
    "--formal-channel-capacity", default=2, type=click.IntRange(max=_MAX_QUEUE), help="Formal worker queue capacity"
)
@click.option("--require-native", is_flag=True, help="Abort when native bridge is unavailable")
@click.option("--json-out", is_flag=True, help="Emit JSON instead of text")
def run_hardware_campaign(
    neurons: int,
    seed: int,
    state_init_r: float | None,
    state_init_z: float | None,
    plant_gain: float,
    target_r: float,
    target_z: float,
    beta_n_limit: float,
    itpa_cgb: str | None,
    itpa_path: str | None,
    kuramoto_weights: str | None,
    transport_endpoint: str,
    transport_port: int,
    transport_ttl: int,
    transport_max_queue: int,
    transport_backend: str,
    execution_backend: str,
    heartbeat_port: int,
    heartbeat_timeout_ms: int,
    core_snn: int,
    core_z3: int,
    core_net: int,
    core_hb: int,
    steps: int | None,
    runtime_s: float | None,
    tick_interval_s: float,
    pacing_mode: str,
    runtime_admission_policy: str,
    max_publish_failures: int | None,
    formal_mode: str,
    formal_stride: int,
    formal_depth: int,
    formal_max_marking: int,
    formal_channel_capacity: int,
    require_native: bool,
    json_out: bool,
) -> None:
    """Launch the Rust-native execution plane from Python control layer."""
    from scpn_control.core.rust_engine import NeuroCyberneticEngine

    engine = NeuroCyberneticEngine(
        n_neurons=neurons,
        seed=seed,
        plant_gain=plant_gain,
        state_init_r=6.2 if state_init_r is None else float(state_init_r),
        state_init_z=0.0 if state_init_z is None else float(state_init_z),
    )
    if require_native and not engine.native_backend_available:
        raise click.ClickException("Native bridge not available: _NATIVE_CONTROLLER_AVAILABLE is False.")

    targets = {
        "target_r": float(target_r),
        "target_z": float(target_z),
        "beta_n_limit": float(beta_n_limit),
    }
    if itpa_cgb is not None:
        target_c_gb = _coerce_float("itpa_cgb", itpa_cgb)
        if target_c_gb is None:
            raise click.ClickException("--itpa-cgb must be numeric")
        targets["c_gB"] = target_c_gb
    engine.configure_acados_targets(targets)

    if itpa_path is None:
        default_itpa = _REPO_ROOT / "validation" / "reference_data" / "itpa" / "gyro_bohm_coefficients.json"
        if default_itpa.exists():
            _ = engine.configure_itpa_gyro_bohm(default_itpa)
    else:
        _ = engine.configure_itpa_gyro_bohm(itpa_path)

    if kuramoto_weights is not None:
        _ = engine.configure_kuramoto_weights(kuramoto_weights)

    engine.configure_transport(
        endpoint=transport_endpoint,
        port=transport_port,
        ttl=transport_ttl,
        max_queue=transport_max_queue,
        backend=transport_backend,
        heartbeat_port=heartbeat_port,
        heartbeat_timeout_ms=heartbeat_timeout_ms,
    )

    engine.configure_execution_affinity(core_snn=core_snn, core_z3=core_z3, core_net=core_net, core_hb=core_hb)
    engine.configure_native_formal_verification(
        enabled=formal_mode != "disabled",
        mode=formal_mode,
        max_marking=formal_max_marking,
        max_depth=formal_depth,
        dispatch_interval_steps=formal_stride,
        channel_capacity=formal_channel_capacity,
    )
    if max_publish_failures is not None:
        engine.set_max_publish_failures(max_publish_failures)

    try:
        summary = engine.execute_hardware_loop(
            steps=steps,
            runtime_s=runtime_s,
            tick_interval_s=tick_interval_s,
            max_publish_failures=max_publish_failures,
            core_snn=core_snn,
            core_z3=core_z3,
            core_net=core_net,
            core_hb=core_hb,
            execution_backend=execution_backend,
            pacing_mode=pacing_mode,
            runtime_admission_policy=runtime_admission_policy,
        )
        _emit_campaign_result(summary, json_out=json_out)
    except RuntimeError as exc:
        emergency = engine.execute_emergency_shutdown()
        _LOGGER.critical("Campaign aborted by runtime safety system: %s", exc)
        if not isinstance(emergency, dict):
            emergency = {}
        payload = {"status": "runtime_aborted", "error": str(exc), "emergency": emergency}
        if json_out:
            click.echo(json.dumps(finite_or_null(payload), indent=2, allow_nan=False))
        else:
            click.echo(f"Campaign aborted: {exc}", err=True)
            click.echo(f"Emergency telemetry: {emergency}", err=True)
    except KeyboardInterrupt:
        emergency = engine.execute_emergency_shutdown()
        payload = {"status": "keyboard_interrupt", "emergency": emergency}
        if json_out:
            click.echo(json.dumps(finite_or_null(payload), indent=2, allow_nan=False))
        else:
            click.echo("Campaign interrupted by operator", err=True)
            click.echo(f"Emergency telemetry: {emergency}", err=True)


@main.command("acquire-mdsplus-shot")
@click.option(
    "--spec-json",
    type=click.Path(exists=True, dir_okay=False, readable=True),
    help="Versioned acquisition spec JSON; replaces --tree/--shot/--signal",
)
@click.option("--tree", help="MDSplus tree name")
@click.option("--shot", type=int, help="Shot number")
@click.option("--signal", "signals_json", multiple=True, help="Signal JSON with name/node/units/timebase")
@click.option("--output-npz", required=True, type=click.Path(dir_okay=False), help="Output NPZ path")
@click.option("--manifest-json", required=True, type=click.Path(dir_okay=False), help="Output manifest JSON path")
@click.option("--source-uri", help="Source URI for provenance; defaults to mdsplus://TREE/SHOT")
@click.option("--access-policy", default="facility-approved", show_default=True, help="Access policy label")
@click.option("--licence", default="facility data policy", show_default=True, help="Licence or facility data policy")
@click.option("--retrieved-at", help="UTC retrieval timestamp for reproducible tests")
@click.option("--json-out", is_flag=True, help="Emit JSON")
def acquire_mdsplus_shot_command(
    spec_json: str | None,
    tree: str | None,
    shot: int | None,
    signals_json: tuple[str, ...],
    output_npz: str,
    manifest_json: str,
    source_uri: str | None,
    access_policy: str,
    licence: str,
    retrieved_at: str | None,
    json_out: bool,
) -> None:
    """Acquire selected MDSplus shot signals and write a validated manifest."""
    from scpn_control.core.mdsplus_acquisition import acquire_mdsplus_shot, load_mdsplus_acquisition_request

    try:
        if spec_json is not None:
            request = load_mdsplus_acquisition_request(spec_json)
            tree = request.tree
            shot = request.shot
            signal_specs = request.signals
            source_uri = source_uri or request.source_uri
            access_policy = request.access_policy
            licence = request.licence
        else:
            if tree is None:
                raise ValueError("--tree is required unless --spec-json is supplied")
            if shot is None:
                raise ValueError("--shot is required unless --spec-json is supplied")
            if not signals_json:
                raise ValueError("at least one --signal is required unless --spec-json is supplied")
            signal_specs = [_parse_mdsplus_signal_spec(raw) for raw in signals_json]

        result = acquire_mdsplus_shot(
            tree=tree,
            shot=shot,
            signals=signal_specs,
            output_npz=output_npz,
            manifest_json=manifest_json,
            source_uri=source_uri or f"mdsplus://{tree}/{shot}",
            access_policy=access_policy,
            licence=licence,
            retrieved_at=retrieved_at,
        )
    except (RuntimeError, ValueError, json.JSONDecodeError, KeyError) as exc:
        payload: dict[str, object] = {"status": "fail", "error": str(exc)}
        if json_out:
            click.echo(json.dumps(finite_or_null(payload), indent=2, allow_nan=False))
        else:
            click.echo(f"Status: {payload['status']}")
            click.echo(f"Error: {payload['error']}")
        raise click.exceptions.Exit(1) from exc

    payload = {
        "status": "pass",
        "dataset_id": result.dataset_id,
        "output_npz": str(result.output_npz),
        "manifest_json": str(result.manifest_json),
        "checksum_sha256": result.checksum_sha256,
    }
    if json_out:
        click.echo(json.dumps(finite_or_null(payload), indent=2, allow_nan=False))
    else:
        click.echo(f"Dataset: {payload['dataset_id']}")
        click.echo(f"Output NPZ: {payload['output_npz']}")
        click.echo(f"Manifest: {payload['manifest_json']}")
        click.echo(f"Status: {payload['status']}")


def _parse_mdsplus_signal_spec(raw: str) -> MDSplusSignalSpec:
    """Parse one JSON signal specification into an ``MDSplusSignalSpec``."""
    from scpn_control.core.mdsplus_acquisition import MDSplusSignalSpec

    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise ValueError("signal specification must be a JSON object")
    return MDSplusSignalSpec(
        name=str(payload["name"]),
        node=str(payload["node"]),
        units=str(payload["units"]),
        timebase=str(payload["timebase"]),
    )


@main.command()
@click.option("--port", default=8765, type=click.IntRange(max=_MAX_PORT), help="WebSocket port")
@click.option("--host", default="127.0.0.1", help="Bind address")
@click.option("--layers", default=16, type=click.IntRange(max=_MAX_LAYERS), help="Kuramoto layers (L)")
@click.option("--n-per", default=50, type=click.IntRange(max=_MAX_OSCILLATORS_PER_LAYER), help="Oscillators per layer")
@click.option("--zeta", default=0.5, type=float, help="Global field coupling zeta")
@click.option("--psi", default=0.0, type=float, help="Initial Psi driver")
@click.option("--tick-interval", default=0.001, type=float, help="Seconds between ticks")
@click.option("--api-key", envvar="SCPN_PHASE_WS_API_KEY", default=None, help="API key required for remote binds")
@click.option("--command-rate-limit", default=20, type=int, help="Maximum commands per connection window")
@click.option("--command-rate-window-s", default=1.0, type=float, help="Command rate-limit window in seconds")
@click.option(
    "--max-payload-bytes",
    default=65536,
    type=int,
    help="Maximum WebSocket command payload size in bytes",
)
@click.option(
    "--max-client-write-buffer-bytes",
    default=262144,
    type=int,
    help="Maximum per-client WebSocket outbound write buffer before ejection",
)
@click.option("--allow-unauthenticated-clients", is_flag=True, help="Allow unauthenticated local development clients")
@click.option("--allow-query-token-auth", is_flag=True, help="Allow token query-string authentication")
@click.option("--require-tls", is_flag=True, help="Require TLS before starting the phase stream")
@click.option(
    "--allow-insecure-remote", is_flag=True, help="Allow plaintext non-loopback binds for isolated lab networks"
)
@click.option("--allowed-origin", multiple=True, help="Allowed browser Origin header; repeat for multiple origins")
@click.option(
    "--allowed-action",
    multiple=True,
    type=click.Choice(["reset", "set_pac_gamma", "set_psi", "stop"]),
    help="Allowed command action; repeat to restrict the control surface",
)
@click.option(
    "--tls-cert", default=None, type=click.Path(exists=True, dir_okay=False), help="TLS certificate for wss://"
)
@click.option(
    "--tls-key", default=None, type=click.Path(exists=True, dir_okay=False), help="TLS private key for wss://"
)
def live(
    port: int,
    host: str,
    layers: int,
    n_per: int,
    zeta: float,
    psi: float,
    tick_interval: float,
    api_key: str | None,
    command_rate_limit: int,
    command_rate_window_s: float,
    max_payload_bytes: int,
    max_client_write_buffer_bytes: int,
    allow_unauthenticated_clients: bool,
    allow_query_token_auth: bool,
    require_tls: bool,
    allow_insecure_remote: bool,
    allowed_origin: tuple[str, ...],
    allowed_action: tuple[str, ...],
    tls_cert: str | None,
    tls_key: str | None,
) -> None:
    """Start the WebSocket oscillator-model stream.

    Streams Kuramoto R/V/lambda model snapshots over ws://<host>:<port>.
    This command does not connect to reactor diagnostics or actuators.
    Connect with: examples/streamlit_ws_client.py or any WS client.
    """
    import logging
    import ssl

    from scpn_control.phase.realtime_monitor import RealtimeMonitor
    from scpn_control.phase.ws_phase_stream import PhaseStreamServer

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    tls_context = None
    if tls_cert or tls_key:
        if not tls_cert or not tls_key:
            raise click.ClickException("--tls-cert and --tls-key must be provided together")
        tls_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls_context.load_cert_chain(tls_cert, tls_key)

    scheme = "wss" if tls_context is not None else "ws"
    click.echo(f"Starting phase-model stream on {scheme}://{host}:{port}")
    click.echo(f"  L={layers}, N_per={n_per}, zeta={zeta}, psi={psi}")
    click.echo("  Ctrl-C to stop")

    mon = RealtimeMonitor.from_paper27(
        L=layers,
        N_per=n_per,
        zeta_uniform=zeta,
        psi_driver=psi,
    )
    server = PhaseStreamServer(
        monitor=mon,
        tick_interval_s=tick_interval,
        api_key=api_key,
        command_rate_limit=command_rate_limit,
        command_rate_window_s=command_rate_window_s,
        max_payload_bytes=max_payload_bytes,
        max_client_write_buffer_bytes=max_client_write_buffer_bytes,
        require_client_auth=not allow_unauthenticated_clients,
        allow_query_token_auth=allow_query_token_auth,
        require_tls=require_tls,
        allow_insecure_remote=allow_insecure_remote,
        allowed_origins=allowed_origin,
        allowed_actions=allowed_action or ("set_psi", "set_pac_gamma", "reset", "stop"),
    )
    server.serve_sync(host=host, port=port, ssl_context=tls_context)


@main.command(name="hil-test")
@click.option("--shots-dir", default="validation/reference_data/diiid/disruption_shots", type=str)
@click.option("--json-out", is_flag=True, help="Emit JSON")
def hil_test(shots_dir: str, json_out: bool) -> None:
    """Hardware-in-the-loop test campaign against reference shots."""
    from pathlib import Path

    shots_path = Path(shots_dir)
    if not shots_path.exists():
        click.echo(f"ERROR: Shots directory not found: {shots_dir}", err=True)
        sys.exit(1)

    import zipfile

    from scpn_control._npz import NpzSizeError, load_npz_capped

    shot_files = sorted(shots_path.glob("*.npz"))
    results: list[dict[str, object]] = []
    for sf in shot_files:
        # Caller-supplied archives: cap the decompressed size (bomb defence) and fail
        # each file closed rather than crashing the whole campaign on one bad archive.
        try:
            data = load_npz_capped(sf)
        except (NpzSizeError, OSError, ValueError, zipfile.BadZipFile) as exc:
            results.append({"shot": sf.stem, "status": "rejected", "error": str(exc)})
            continue
        results.append(
            {
                "shot": sf.stem,
                "keys": list(data.keys()),
                "status": "loaded",
            }
        )

    summary = {
        "shots_dir": str(shots_dir),
        "n_shots": len(results),
        "shots": results,
    }

    if json_out:
        click.echo(json.dumps(finite_or_null(summary), indent=2, allow_nan=False))
    else:
        click.echo(f"Loaded {len(results)} shots from {shots_dir}")
        for r in results:
            keys = r.get("keys")
            if isinstance(keys, list):
                click.echo(f"  {r['shot']}: {len(keys)} arrays")
            else:
                click.echo(f"  {r['shot']}: rejected ({r.get('error', '')})")


@main.command()
@click.option("--json-out", is_flag=True, help="Emit JSON")
def info(json_out: bool) -> None:
    """Print environment and backend information."""
    from pathlib import Path

    import scpn_control

    rust_status = "available" if scpn_control.RUST_BACKEND else "not installed"

    weights_dir = Path(__file__).resolve().parents[2] / "weights"
    weight_files = sorted(weights_dir.glob("*.npz")) if weights_dir.exists() else []

    result = {
        "version": scpn_control.__version__,
        "rust_backend": scpn_control.RUST_BACKEND,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "weights": [w.name for w in weight_files],
        "source_modules": len(list((Path(__file__).resolve().parent).rglob("*.py"))),
        "test_files": len(list((Path(__file__).resolve().parent.parent.parent.parent / "tests").glob("test_*.py"))),
    }

    if json_out:
        click.echo(json.dumps(finite_or_null(result), indent=2, allow_nan=False))
    else:
        click.echo(f"scpn-control {result['version']}")
        click.echo(f"  Rust backend: {rust_status}")
        click.echo(f"  Python: {result['python']}")
        click.echo(f"  NumPy: {result['numpy']}")
        click.echo(f"  Weights: {len(weight_files)} files")
        for w in weight_files:
            click.echo(f"    {w.name} ({w.stat().st_size / 1024:.0f} KB)")


for _reference_command in REFERENCE_VALIDATOR_COMMANDS:
    main.add_command(_reference_command)

for _evidence_command in EVIDENCE_VALIDATOR_COMMANDS:
    main.add_command(_evidence_command)


if __name__ == "__main__":
    main()
