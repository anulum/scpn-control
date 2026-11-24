# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Differentiable scenario evidence benchmark
"""Publish bounded evidence for the coupled differentiable scenario facade."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

REPO_ROOT = Path(__file__).resolve().parents[1]
# Run as a command (a script or ``python -m``), put the checkout's sources first; an import as
# ``validation.<module>`` leaves the caller's import path unchanged.
if (__name__ == "__main__" or __package__ in {None, ""}) and str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from scpn_control.benchmark_records import portable_argument, require_recorded_campaign

REPORT_DIR = Path(__file__).resolve().parent / "reports"
JSON_REPORT = REPORT_DIR / "differentiable_scenario_readiness.json"
MD_REPORT = REPORT_DIR / "differentiable_scenario_readiness.md"
SCHEMA_VERSION = "scpn-control.differentiable-scenario-readiness.v1"


def _profiles(rho: npt.NDArray[np.floating[Any]]) -> npt.NDArray[np.floating[Any]]:
    """Return the fixed (Te, Ti, ne, n_impurity) profiles on ``rho``, stacked as shape (4, n_rho)."""
    te = 8.0 * np.exp(-((rho - 0.35) ** 2) / 0.03) + 0.2
    ti = 6.0 * np.exp(-((rho - 0.42) ** 2) / 0.04) + 0.2
    ne = 4.0 + 0.8 * (1.0 - rho**2)
    nz = 0.03 + 0.02 * np.exp(-((rho - 0.65) ** 2) / 0.02)
    return np.stack([te, ti, ne, nz])


def _scenario_fixture() -> tuple[npt.NDArray[np.floating[Any]], ...]:
    """Return the fixed coupled-scenario inputs on 16 radial points and three rollout steps.

    The target is the NumPy rollout of the fixture sources, offset in two
    channels so the source gradient is nonzero. The tuple order is params,
    profiles, chi, sources, target, rho, r_grid, z_grid, dt, edge.
    """
    from scpn_control.core.differentiable_transport import differentiable_transport_rollout

    rho = np.linspace(0.05, 1.0, 16)
    profiles = _profiles(rho)
    chi = np.stack(
        [
            0.20 + 0.02 * rho,
            0.16 + 0.02 * rho,
            0.04 + 0.005 * rho,
            0.012 + 0.001 * rho,
        ]
    )
    edge = np.array([0.2, 0.2, 4.0, 0.03])
    dt = np.array([8.0e-4])
    sources = np.zeros((3, 4, rho.size))
    sources[:, 0, 4:8] = 0.01
    sources[:, 2, 3:7] = 0.004
    target = np.asarray(
        differentiable_transport_rollout(profiles, chi, sources, rho, float(dt[0]), edge, use_jax=False)
    )
    target[:, 0, 5:9] += 0.05
    target[:, 2, 4:8] += 0.02
    r_grid = np.linspace(1.2, 2.2, rho.size)
    z_grid = np.linspace(-0.8, 0.8, 13)
    params = np.array([1.3, 0.7])
    return params, profiles, chi, sources, target, rho, r_grid, z_grid, dt, edge


def _loadavg() -> tuple[float, float, float] | None:
    """Return the 1-, 5- and 15-minute load averages, or None where they are unavailable."""
    getloadavg = getattr(os, "getloadavg", None)
    if getloadavg is None:
        return None
    try:
        load1, load5, load15 = getloadavg()
        return (float(load1), float(load5), float(load15))
    except OSError:
        return None


def _blocked_payload(reason: str) -> dict[str, Any]:
    """Return the blocked report payload that records ``reason`` and makes no gradient claim."""
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "blocked",
        "reason": reason,
        "claim_status": "no coupled-scenario gradient claim; JAX backend unavailable",
    }


def _write_markdown(payload: dict[str, Any], path: Path) -> None:
    """Write the Markdown summary of a blocked or passing payload, creating the parent directory."""
    status = str(payload["status"])
    readiness = payload.get("readiness", {})
    raw_blocked_reasons = readiness.get("blocked_reasons", []) if isinstance(readiness, dict) else []
    blocked_reasons = list(raw_blocked_reasons) if isinstance(raw_blocked_reasons, list | tuple) else []
    lines = [
        "",
        "# Differentiable Scenario Readiness",
        "",
        f"- Status: `{status}`",
        f"- Schema: `{payload['schema_version']}`",
        f"- Claim status: `{payload['claim_status']}`",
    ]
    if status == "blocked":
        lines.extend(["", f"Reason: {payload['reason']}"])
    else:
        campaign = payload["campaign_metadata"]
        audit = payload["gradient_audit"]
        benchmark = payload["benchmark_context"]
        lines.extend(
            [
                f"- Campaign digest: `{readiness['campaign_sha256']}`",
                f"- Audit digest: `{readiness['gradient_audit_sha256']}`",
                f"- Backend: `{campaign['backend']}`",
                f"- Radial points: `{campaign['n_rho']}`",
                f"- Rollout steps: `{campaign['n_steps']}`",
                f"- Flux grid: `{list(campaign['flux_grid_shape'])}`",
                f"- Gradient tolerance: `{campaign['gradient_tolerance']}`",
                f"- Audit passed: `{audit['passed']}`",
                f"- p95 audit latency: `{readiness['latency_p95_ms']}` ms",
                f"- Claim admissible: `{readiness['claim_admissible']}`",
                f"- Blocked reasons: `{blocked_reasons}`",
                f"- Timing context: `{benchmark['isolation']}`",
                "",
                "The timing value is local non-isolated admission evidence only. It is not",
                "a hardware benchmark, real-time guarantee, or facility-control claim.",
            ]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse ``--json-out`` and ``--md-out``; both default to the committed report paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json-out",
        type=Path,
        default=JSON_REPORT,
        help="JSON evidence output (default: validation/reports/differentiable_scenario_readiness.json)",
    )
    parser.add_argument(
        "--md-out",
        type=Path,
        default=MD_REPORT,
        help="Markdown evidence output (default: validation/reports/differentiable_scenario_readiness.md)",
    )
    return parser.parse_args(argv)


def _producer_command(json_out: Path, md_out: Path) -> str:
    """Return the shell-quoted command line that reproduces this run's outputs.

    Absolute output paths inside the checkout are recorded relative to it, so a
    committed report does not carry the host's directory layout; other paths
    keep the caller's spelling.
    """
    return shlex.join(
        [
            "python",
            "validation/benchmark_differentiable_scenario.py",
            "--json-out",
            portable_argument(json_out.as_posix(), REPO_ROOT),
            "--md-out",
            portable_argument(md_out.as_posix(), REPO_ROOT),
        ]
    )


def main(argv: list[str] | None = None) -> int:
    """Generate differentiable-scenario readiness evidence."""
    from scpn_control.core.differentiable_scenario import (
        assert_differentiable_scenario_gradient_consistent,
        differentiable_scenario_readiness_evidence,
        has_jax,
        scenario_campaign_metadata,
    )

    args = _parse_args(argv)
    json_out = Path(args.json_out)
    md_out = Path(args.md_out)
    require_recorded_campaign(json_out, md_out, repository_root=REPO_ROOT)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    if not has_jax():
        payload = _blocked_payload("JAX is required for coupled differentiable scenario gradient evidence")
        json_out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        _write_markdown(payload, md_out)
        return 0

    params, profiles, chi, sources, target, rho, r_grid, z_grid, dt, edge = _scenario_fixture()
    tolerance = 5.0e-4
    assert_differentiable_scenario_gradient_consistent(
        params,
        profiles,
        chi,
        sources,
        target,
        rho,
        r_grid,
        z_grid,
        float(dt[0]),
        edge,
        tolerance=tolerance,
    )
    load_before = _loadavg()
    durations_ms: list[float] = []
    audit = None
    for _ in range(5):
        started = time.perf_counter()
        audit = assert_differentiable_scenario_gradient_consistent(
            params,
            profiles,
            chi,
            sources,
            target,
            rho,
            r_grid,
            z_grid,
            float(dt[0]),
            edge,
            tolerance=tolerance,
        )
        durations_ms.append((time.perf_counter() - started) * 1000.0)
    assert audit is not None
    load_after = _loadavg()
    metadata = scenario_campaign_metadata(
        params,
        profiles,
        chi,
        sources,
        rho,
        r_grid,
        z_grid,
        float(dt[0]),
        edge,
        backend="jax",
        gradient_tolerance=tolerance,
    )
    p95_ms = float(np.percentile(np.asarray(durations_ms, dtype=float), 95.0))
    readiness = differentiable_scenario_readiness_evidence(
        metadata,
        audit,
        latency_p95_ms=p95_ms,
        traceability_passed=False,
    )
    payload = {
        "schema_version": SCHEMA_VERSION,
        "status": "pass",
        "claim_status": "bounded coupled differentiable scenario evidence only; full-fidelity claim remains blocked",
        "campaign_metadata": asdict(metadata),
        "gradient_audit": asdict(audit),
        "readiness": asdict(readiness),
        "benchmark_context": {
            "command": _producer_command(json_out, md_out),
            "isolation": "local_non_isolated_admission_smoke",
            "warmup_runs": 1,
            "timed_runs": len(durations_ms),
            "durations_ms": durations_ms,
            "loadavg_before": load_before,
            "loadavg_after": load_after,
        },
    }
    json_out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_markdown(payload, md_out)
    return 0


if __name__ == "__main__":
    main()
