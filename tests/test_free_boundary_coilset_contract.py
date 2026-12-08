# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Free-Boundary Coil-Set Contract Tests
"""Contract tests for the free-boundary coil-set builder and outer solve.

The configuration builder must refuse every malformed ``free_boundary``
section with a message naming the offending key, the outer solve must refuse
an iteration limit below one, and divertor strike points without a flux
target or separatrix must track their own sampled flux.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scpn_control.core.fusion_kernel import FusionKernel

_STRIKE_POINTS = [[3.25, -2.5], [4.75, -2.5]]
_TARGET_POINTS = [[3.5, 0.0], [4.0, 0.5]]


def _kernel(tmp_path: Path, free_boundary: dict[str, Any] | None = None) -> FusionKernel:
    """Return a small free-boundary kernel built from a written configuration."""
    cfg: dict[str, Any] = {
        "reactor_name": "Coil-Set-Contract",
        "grid_resolution": [12, 12],
        "dimensions": {"R_min": 2.0, "R_max": 6.0, "Z_min": -3.0, "Z_max": 3.0},
        "physics": {"plasma_current_target": 1.0, "vacuum_permeability": 1.0},
        "coils": [
            {"name": "PF1", "r": 3.0, "z": 4.0, "current": 2.0},
            {"name": "PF2", "r": 5.0, "z": -4.0, "current": -1.0},
        ],
        "solver": {
            "max_iterations": 10,
            "convergence_threshold": 1e-4,
            "relaxation_factor": 0.15,
            "solver_method": "sor",
            "boundary_variant": "free_boundary",
        },
    }
    if free_boundary is not None:
        cfg["free_boundary"] = free_boundary
    path = tmp_path / "coilset.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return FusionKernel(path)


@pytest.mark.parametrize(
    ("free_boundary", "message"),
    [
        ({"current_limits": [1.0]}, "free_boundary.current_limits must match the number of coils."),
        ({"target_flux_points": [[3.5, 0.0, 1.0]]}, "free_boundary.target_flux_points must have shape (n_pts, 2)."),
        (
            {"target_flux_values": [0.1, 0.2]},
            "free_boundary.target_flux_values requires free_boundary.target_flux_points.",
        ),
        (
            {"target_flux_points": _TARGET_POINTS, "target_flux_values": [0.1, 0.2, 0.3]},
            "free_boundary.target_flux_values must match the number of target_flux_points.",
        ),
        ({"x_point_target": [4.0, -1.0, 0.0]}, "free_boundary.x_point_target must have shape (2,)."),
        ({"x_point_flux_target": float("nan")}, "free_boundary.x_point_flux_target must be finite."),
        ({"x_point_weight": -1.0}, "free_boundary.x_point_weight must be finite and >= 0."),
        ({"x_point_null_weight": float("inf")}, "free_boundary.x_point_null_weight must be finite and >= 0."),
        ({"divertor_strike_points": [3.25, -2.5]}, "free_boundary.divertor_strike_points must have shape (n_pts, 2)."),
        (
            {"divertor_flux_values": [0.1, 0.2]},
            "free_boundary.divertor_flux_values requires free_boundary.divertor_strike_points.",
        ),
        (
            {"divertor_strike_points": _STRIKE_POINTS, "divertor_flux_values": [0.1]},
            "free_boundary.divertor_flux_values must match the number of divertor_strike_points.",
        ),
        ({"divertor_weight": float("nan")}, "free_boundary.divertor_weight must be finite and >= 0."),
    ],
    ids=[
        "limits",
        "target-shape",
        "target-orphan",
        "target-count",
        "xpt-shape",
        "xpt-flux",
        "xpt-weight",
        "xpt-null",
        "div-shape",
        "div-orphan",
        "div-count",
        "div-weight",
    ],
)
def test_builder_refuses_a_malformed_free_boundary_section(
    tmp_path: Path, free_boundary: dict[str, Any], message: str
) -> None:
    """Each malformed key fails with the exact message that names it."""
    kernel = _kernel(tmp_path, free_boundary)

    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        kernel.build_coilset_from_config()


@pytest.mark.parametrize("max_outer_iter", [0, -1], ids=["zero", "negative"])
def test_outer_solve_refuses_an_iteration_limit_below_one(tmp_path: Path, max_outer_iter: int) -> None:
    """An outer solve that would run no iteration is refused before any work."""
    kernel = _kernel(tmp_path, {"x_point_target": [4.2, -1.4], "divertor_strike_points": _STRIKE_POINTS})
    coils = kernel.build_coilset_from_config()
    psi_before = kernel.Psi.copy()

    with pytest.raises(ValueError, match=r"^max_outer_iter must be >= 1\.$"):
        kernel.solve_free_boundary(coils, max_outer_iter=max_outer_iter, optimize_shape=True)

    np.testing.assert_array_equal(kernel.Psi, psi_before)


def test_single_outer_iteration_resolves_every_requested_target(tmp_path: Path) -> None:
    """One outer iteration already sets the X-point and divertor targets it reports."""
    kernel = _kernel(
        tmp_path,
        {"x_point_target": [4.2, -1.4], "x_point_flux_target": 0.15, "divertor_strike_points": _STRIKE_POINTS},
    )
    coils = kernel.build_coilset_from_config()

    result = kernel.solve_free_boundary(coils, max_outer_iter=1, optimize_shape=True)

    assert result["outer_iterations"] == 1
    assert result["x_point_objective_mode"] == "explicit_target"
    assert result["x_point_flux_target"] == pytest.approx(0.15)
    assert result["x_point_flux_error"] == pytest.approx(result["x_point_flux_actual"] - 0.15)
    assert result["divertor_objective_mode"] == "derived_separatrix"
    np.testing.assert_allclose(result["divertor_flux_target"], [0.15, 0.15])
    assert result["divertor_error_final_rms"] is not None


def test_divertor_strike_points_alone_track_their_own_flux(tmp_path: Path) -> None:
    """Without a flux value or separatrix, the targets are the sampled strike-point flux."""
    kernel = _kernel(tmp_path, {"divertor_strike_points": _STRIKE_POINTS})
    coils = kernel.build_coilset_from_config()
    strike_points = np.asarray(_STRIKE_POINTS, dtype=np.float64)

    targets, mode = kernel._resolve_divertor_flux_targets(coils, None)

    assert mode == "self_flux_tracking"
    assert targets is not None
    np.testing.assert_array_equal(targets, kernel._sample_flux_at_points(strike_points))

    result = kernel.solve_free_boundary(coils, max_outer_iter=1, optimize_shape=True)

    assert result["divertor_objective_mode"] == "self_flux_tracking"
    assert result["x_point_objective_mode"] == "disabled"
    assert result["shape_objective_mode"] == "disabled"
    assert np.asarray(result["divertor_flux_target"]).shape == (2,)
    assert np.all(np.isfinite(result["divertor_flux_target"]))
