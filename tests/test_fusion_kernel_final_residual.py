# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Fusion Kernel Final-Residual Contract Tests
"""The final Grad-Shafranov residual that the Picard and Newton solves report.

A Picard solve that diverges on its first iteration records no residual and
reports the residual of that iteration's source. A Newton solve always records
at least one residual, even with a single iteration, and reports the last one.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scpn_control._typing import FloatArray
from scpn_control.core.fusion_kernel import FusionKernel


def _kernel(tmp_path: Path, *, method: str, max_iterations: int) -> FusionKernel:
    """Return a small kernel for one solver method and iteration limit."""
    cfg: dict[str, Any] = {
        "reactor_name": "Final-Residual",
        "grid_resolution": [12, 12],
        "dimensions": {"R_min": 1.0, "R_max": 2.0, "Z_min": -1.0, "Z_max": 1.0},
        "physics": {"plasma_current_target": 1.0, "vacuum_permeability": 1.0},
        "coils": [],
        "solver": {
            "max_iterations": max_iterations,
            "convergence_threshold": 1e-12,
            "relaxation_factor": 0.1,
            "solver_method": method,
            "fail_on_diverge": False,
        },
    }
    path = tmp_path / f"{method}.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return FusionKernel(path)


def test_picard_divergence_on_the_first_iteration_reports_its_source_residual(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No residual was recorded, so the reported one is that of the diverged iteration's source."""
    kernel = _kernel(tmp_path, method="sor", max_iterations=3)
    current = np.full_like(kernel.Psi, 0.5)
    nans = np.full_like(kernel.Psi, np.nan)

    def diverged_solve(source: FloatArray, boundary: FloatArray) -> FloatArray:
        """Return a non-finite flux map, as a diverged elliptic solve would."""
        return nans.copy()

    def fixed_current(psi_axis: float, psi_boundary: float) -> FloatArray:
        """Return the same non-zero plasma current on every iteration."""
        return current.copy()

    monkeypatch.setattr(kernel, "_elliptic_solve", diverged_solve)
    monkeypatch.setattr(kernel, "update_plasma_source_nonlinear", fixed_current)

    result = kernel.solve_equilibrium()

    assert result["converged"] is False
    assert result["gs_residual_history"] == []
    expected = kernel._compute_gs_residual_rms(-1.0 * kernel.RR * current)
    assert np.isfinite(expected)
    assert expected > 0.0
    assert result["gs_residual"] == pytest.approx(expected)
    assert result["gs_residual_best"] == pytest.approx(expected)


def test_picard_solve_reports_its_last_recorded_residual(tmp_path: Path) -> None:
    """A Picard solve that records residuals reports the last and the best of them."""
    kernel = _kernel(tmp_path, method="sor", max_iterations=4)

    result = kernel.solve_equilibrium()

    history = result["gs_residual_history"]
    assert len(history) == 4
    assert result["gs_residual"] == history[-1]
    assert result["gs_residual_best"] == min(history)


@pytest.mark.parametrize("max_iterations", [1, 2, 5], ids=["one", "two", "five"])
def test_newton_solve_always_records_and_reports_a_residual(tmp_path: Path, max_iterations: int) -> None:
    """Even a single Newton iteration, with no warm-up step, records the residual it reports."""
    kernel = _kernel(tmp_path, method="newton", max_iterations=max_iterations)

    result = kernel.solve_equilibrium()

    history = result["gs_residual_history"]
    assert len(history) >= 1
    assert result["gs_residual"] == history[-1]
    assert result["gs_residual_best"] == min(history)
    assert np.isfinite(result["gs_residual"])
