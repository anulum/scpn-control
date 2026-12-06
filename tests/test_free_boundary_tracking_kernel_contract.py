# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Free-boundary tracker kernel-contract, absent-objective and demo-default tests
"""Reach the tracker's kernel-contract guards, absent-objective tolerances and demo default.

The kernel comes from a caller-supplied ``kernel_factory``, so these tests build a small
linear test kernel and change its coilset after construction, as a factory may.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from scpn_control.control.free_boundary_tracking import (
    FreeBoundaryTrackingController,
    run_free_boundary_tracking,
)
from scpn_control.core.fusion_kernel import CoilSet

_BOUNDARY = np.array([[3.4, -0.1], [4.0, 0.3], [4.6, -0.4]], dtype=np.float64)
_DIVERTOR = np.array([[3.1, -2.6], [4.9, -2.6]], dtype=np.float64)
_X_TARGET = np.array([4.2, -1.4], dtype=np.float64)
_TARGET = np.array([0.12, 0.18, 0.10, 4.2, -1.4, 0.15, 0.15, 0.15], dtype=np.float64)
_RESPONSE = np.array(
    [
        [0.60, -0.20, 0.15, 0.05],
        [0.10, 0.55, -0.15, 0.05],
        [-0.20, 0.10, 0.50, 0.10],
        [0.12, -0.08, 0.03, 0.01],
        [0.05, 0.04, -0.06, 0.02],
        [0.22, 0.10, -0.05, 0.04],
        [0.14, -0.12, 0.18, 0.05],
        [0.11, 0.09, -0.04, 0.16],
    ],
    dtype=np.float64,
)


class _LinearKernel:
    """Linear plant: objectives = target + bias + response @ coil currents, all observable."""

    def __init__(self, _config_file: str) -> None:
        """Start at a biased state with zero coil currents and the shared objective tolerances."""
        self.cfg: dict[str, Any] = {
            "coils": [{"name": f"PF{i}", "current": 0.0} for i in range(1, 5)],
            "free_boundary": {
                "objective_tolerances": {
                    "shape_rms": 0.025,
                    "x_point_position": 0.08,
                    "x_point_flux": 0.03,
                    "divertor_rms": 0.025,
                }
            },
        }
        self.Psi: NDArray[np.float64] = np.zeros((8, 8), dtype=np.float64)
        self._bias: NDArray[np.float64] = _RESPONSE @ np.array([0.45, -0.35, 0.30, -0.20], dtype=np.float64)
        self._state: NDArray[np.float64] = _TARGET + self._bias
        self.coilset_override: CoilSet | None = None

    def build_coilset_from_config(self) -> CoilSet:
        """Return ``coilset_override`` when set, else four limited coils with all targets."""
        if self.coilset_override is not None:
            return self.coilset_override
        return CoilSet(
            positions=[(3.0, 2.2), (3.6, -2.1), (4.4, 2.0), (5.0, -2.2)],
            currents=np.zeros(4, dtype=np.float64),
            turns=[12, 12, 12, 12],
            current_limits=np.full(4, 3.0, dtype=np.float64),
            target_flux_points=_BOUNDARY.copy(),
            target_flux_values=_TARGET[:3].copy(),
            x_point_target=_X_TARGET.copy(),
            x_point_flux_target=float(_TARGET[5]),
            divertor_strike_points=_DIVERTOR.copy(),
            divertor_flux_values=_TARGET[6:].copy(),
        )

    def solve(self, *, coils: CoilSet, **_options: object) -> dict[str, Any]:
        """Move the state linearly with the coil currents and report convergence."""
        currents = np.asarray(coils.currents, dtype=np.float64).reshape(-1)
        self._state = _TARGET + self._bias + _RESPONSE @ currents
        return {"boundary_variant": "free_boundary", "converged": True, "outer_iterations": 1}

    def _sample_flux_at_points(self, points: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the shape or divertor flux entries of the state for the matching probe set."""
        pts = np.asarray(points, dtype=np.float64)
        if pts.shape == _BOUNDARY.shape and np.allclose(pts, _BOUNDARY):
            return self._state[:3].copy()
        return self._state[6:].copy()

    def find_x_point(self, _psi: NDArray[np.float64]) -> tuple[tuple[float, float], float]:
        """Return the X-point position and flux entries of the state."""
        return (float(self._state[3]), float(self._state[4])), float(self._state[5])

    def _interp_psi(self, _r_pt: float, _z_pt: float) -> float:
        """Return the X-point flux entry of the state."""
        return float(self._state[5])


def _factory_with_coilset(change: Callable[[CoilSet], None]) -> Callable[[str], Any]:
    """Return a factory whose kernel serves a coilset changed by ``change`` after construction."""

    def _factory(config_file: str) -> Any:
        """Build the test kernel, then make it serve the changed coilset from now on."""
        kernel = _LinearKernel(config_file)
        coils = kernel.build_coilset_from_config()
        change(coils)
        kernel.coilset_override = coils
        return kernel

    return _factory


class _KernelWithoutCoilsetProvider:
    """A kernel object with a configuration but no ``build_coilset_from_config``."""

    def __init__(self, _config_file: str) -> None:
        """Hold an empty configuration."""
        self.cfg: dict[str, Any] = {}


def test_a_kernel_without_a_coilset_provider_is_refused() -> None:
    """A factory returning a kernel with no coilset provider is a type error."""
    with pytest.raises(TypeError, match="must define build_coilset_from_config"):
        FreeBoundaryTrackingController("dummy.json", kernel_factory=_KernelWithoutCoilsetProvider, verbose=False)


def test_a_kernel_with_an_empty_coilset_is_refused() -> None:
    """Tracking needs at least one external coil."""

    def _empty(coils: CoilSet) -> None:
        """Remove every coil."""
        coils.positions = []

    with pytest.raises(ValueError, match="at least one external coil"):
        FreeBoundaryTrackingController("dummy.json", kernel_factory=_factory_with_coilset(_empty), verbose=False)


def test_current_limits_of_the_wrong_length_are_refused() -> None:
    """One current limit per coil is required."""

    def _three_limits(coils: CoilSet) -> None:
        """Give four coils three limits."""
        coils.current_limits = np.full(3, 3.0, dtype=np.float64)

    with pytest.raises(ValueError, match="must match the number of coils"):
        FreeBoundaryTrackingController("dummy.json", kernel_factory=_factory_with_coilset(_three_limits), verbose=False)


@pytest.mark.parametrize("bad_limit", [0.0, -1.0, float("nan"), float("inf")])
def test_a_non_positive_or_non_finite_current_limit_is_refused(bad_limit: float) -> None:
    """Every coil current limit must be finite and positive."""

    def _bad_last_limit(coils: CoilSet) -> None:
        """Replace the last coil's limit with ``bad_limit``."""
        coils.current_limits = np.array([3.0, 3.0, 3.0, bad_limit], dtype=np.float64)

    with pytest.raises(ValueError, match="finite and > 0"):
        FreeBoundaryTrackingController(
            "dummy.json", kernel_factory=_factory_with_coilset(_bad_last_limit), verbose=False
        )


class _NoXPointKernel(_LinearKernel):
    """Linear kernel without X-point objectives while its configuration keeps X-point tolerances."""

    def build_coilset_from_config(self) -> CoilSet:
        """Return the linear kernel's coilset with the X-point position and flux targets removed."""
        coils = super().build_coilset_from_config()
        coils.x_point_target = None
        coils.x_point_flux_target = None
        return coils


def test_a_tolerance_for_an_absent_objective_never_blocks_a_correction() -> None:
    """X-point tolerances stay configured, but with no X-point block they are not compared.

    The trial correction's regression check skips a tolerance whose metric is absent
    before and after the correction, so shape and divertor tracking still converge.
    """
    summary = run_free_boundary_tracking(
        config_file="dummy.json",
        kernel_factory=_NoXPointKernel,
        shot_steps=4,
        gain=0.8,
        verbose=False,
    )
    assert summary["steps"] == 4
    assert summary["x_point_position_error"] is None
    assert summary["objective_converged"] is True


def test_the_demo_runs_the_repository_iter_configuration_by_default() -> None:
    """With no configuration file the demo resolves the repository's ``iter_config.json``."""
    received: list[str] = []

    def _recording_factory(config_file: str) -> Any:
        """Record the configuration path and build the test kernel."""
        received.append(config_file)
        return _LinearKernel(config_file)

    summary = run_free_boundary_tracking(kernel_factory=_recording_factory, shot_steps=1, verbose=False)
    assert summary["steps"] == 1
    assert len(received) == 1
    assert Path(received[0]).name == "iter_config.json"
    assert Path(received[0]).is_file()
