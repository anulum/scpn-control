# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Real-surface tests for GS elliptic iterators

"""Drive production Jacobi/SOR/Anderson elliptic helpers on real surfaces."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import scpn_control.core.gs_elliptic_iterators as ell
from scpn_control._typing import FloatArray
from scpn_control.core.fusion_kernel import FusionKernel


def _write_config(path: Path, method: str = "sor") -> Path:
    """Write a small 13 x 13 fixed-boundary reactor config for ``method`` and return its path."""
    raw = {
        "reactor_name": "Elliptic-Test",
        "dimensions": {"R_min": 1.0, "R_max": 3.0, "Z_min": -1.5, "Z_max": 1.5},
        "grid_resolution": [13, 13],
        "physics": {"plasma_current_target": 1.0, "vacuum_permeability": 1.0},
        "solver": {"boundary_variant": "fixed", "solver_method": method, "sor_omega": 1.5},
        "coils": [{"r": 3.2, "z": 0.0, "current": 1.0e5, "turns": 1}],
    }
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


def test_owner_jacobi_and_sor_match_leaf(tmp_path: Path) -> None:
    """FusionKernel Jacobi/SOR wrappers are the production leaf functions."""
    kernel = FusionKernel(_write_config(tmp_path / "cfg.json"))
    src = np.zeros_like(kernel.Psi)
    src[1:-1, 1:-1] = 0.25
    leaf_j = ell.jacobi_step(kernel.Psi, src, kernel.RR, kernel.dR, kernel.dZ)
    owner_j = kernel._jacobi_step(kernel.Psi, src)
    np.testing.assert_allclose(owner_j, leaf_j, rtol=1.0e-14, atol=1.0e-14)
    leaf_s = ell.sor_step(kernel.Psi, src, kernel.RR, kernel.dR, kernel.dZ, omega=1.4)
    owner_s = kernel._sor_step(kernel.Psi, src, omega=1.4)
    np.testing.assert_allclose(owner_s, leaf_s, rtol=1.0e-14, atol=1.0e-14)
    assert np.all(np.isfinite(owner_j))
    assert np.all(np.isfinite(owner_s))


def test_anderson_step_falls_back_with_insufficient_history() -> None:
    """Anderson mixing with fewer than two residuals returns the latest iterate."""
    psi = np.ones((5, 5))
    result = ell.anderson_step([psi], [psi * 0.1], m=5)
    np.testing.assert_allclose(result, psi)
    assert result is not psi


def test_anderson_step_mixes_well_conditioned_history() -> None:
    """Anderson mixing returns a finite field from a short residual history."""
    psi0 = np.zeros((6, 6))
    psi1 = np.ones((6, 6))
    psi2 = np.full((6, 6), 0.5)
    res0 = psi1 - psi0
    res1 = psi2 - psi1
    mixed = ell.anderson_step([psi0, psi1, psi2], [res0, res1], m=5)
    assert mixed.shape == psi0.shape
    assert np.all(np.isfinite(mixed))


def test_elliptic_solve_python_enforces_boundary(tmp_path: Path) -> None:
    """Python elliptic path enforces Dirichlet boundary from Psi_bc."""
    kernel = FusionKernel(_write_config(tmp_path / "cfg_mg.json", method="jacobi"))
    psi_bc = np.full_like(kernel.Psi, 3.0)
    source = np.zeros_like(kernel.Psi)
    source[1:-1, 1:-1] = 0.1
    out = ell.elliptic_solve_python(
        "jacobi",
        kernel.Psi,
        source,
        psi_bc,
        kernel.RR,
        kernel.dR,
        kernel.dZ,
        omega=1.5,
    )
    np.testing.assert_allclose(out[0, :], 3.0)
    np.testing.assert_allclose(out[-1, :], 3.0)
    np.testing.assert_allclose(out[:, 0], 3.0)
    np.testing.assert_allclose(out[:, -1], 3.0)
    owner = kernel._elliptic_solve(source, psi_bc)
    np.testing.assert_allclose(owner, out, rtol=1.0e-12, atol=1.0e-14)


def test_apply_boundary_conditions_in_place() -> None:
    """Boundary helper writes Psi_bc edges into Psi (production in-place path)."""
    psi = np.zeros((4, 5))
    bc = np.arange(20, dtype=float).reshape(4, 5)
    ell.apply_boundary_conditions(psi, bc)
    np.testing.assert_allclose(psi[0, :], bc[0, :])
    np.testing.assert_allclose(psi[-1, :], bc[-1, :])
    np.testing.assert_allclose(psi[:, 0], bc[:, 0])
    np.testing.assert_allclose(psi[:, -1], bc[:, -1])
    # Interior remains zero.
    np.testing.assert_allclose(psi[1:-1, 1:-1], 0.0)


def test_anderson_step_returns_the_latest_iterate_when_the_gram_matrix_is_singular() -> None:
    """Equal residual differences of magnitude 1e20 swamp the 1e-10 Tikhonov term.

    The Gram matrix is then exactly singular in binary64, ``np.linalg.solve`` raises
    ``LinAlgError``, and the step falls back to a copy of the latest iterate.
    """
    v = np.array([1.0e20, 0.0])
    res_history = [np.zeros(2), v, 2.0 * v]
    psi_history = [np.array([1.0, 2.0]), np.array([3.0, 4.0]), np.array([5.0, 6.0])]
    mixed = ell.anderson_step(psi_history, res_history, m=3)
    np.testing.assert_array_equal(mixed, psi_history[-1])
    assert mixed is not psi_history[-1]


def test_anderson_step_mixes_with_affine_weights_when_gamma_is_one_half() -> None:
    """Residuals with gamma = 0.5 give the weights (0.5, 0.5), which already sum to one.

    With dF = [1, 0] and F1[0] = 0.5 * (1 + 1e-10) the regularised solve gives
    gamma = 0.5, so the step returns the midpoint of the two iterates.
    """
    f1 = np.array([0.5 * (1.0 + 1.0e-10), 0.0])
    res_history = [f1 - np.array([1.0, 0.0]), f1]
    psi_history = [np.array([1.0, 2.0]), np.array([7.0, 8.0])]
    mixed = ell.anderson_step(psi_history, res_history, m=2)
    np.testing.assert_allclose(mixed, [4.0, 5.0], rtol=1.0e-12)


def _constrained_minimal_weights(residuals: list[FloatArray]) -> FloatArray:
    """Return the weights minimising ||sum_j w_j F_j|| subject to sum_j w_j = 1 (KKT system)."""
    stacked = np.column_stack([r.ravel() for r in residuals])
    count = stacked.shape[1]
    kkt = np.zeros((count + 1, count + 1))
    kkt[:count, :count] = 2.0 * stacked.T @ stacked
    kkt[:count, count] = 1.0
    kkt[count, :count] = 1.0
    rhs = np.zeros(count + 1)
    rhs[count] = 1.0
    weights = np.asarray(np.linalg.solve(kkt, rhs)[:count], dtype=np.float64)
    return weights


def test_anderson_weights_give_the_least_squares_minimal_residual() -> None:
    """Mixing the residuals themselves yields the minimal-norm affine combination of them."""
    rng = np.random.default_rng(41)
    residuals = [rng.standard_normal((6, 5)) for _ in range(4)]

    mixed = ell.anderson_step(residuals, residuals, m=4)

    weights = _constrained_minimal_weights(residuals)
    expected = sum(w * r for w, r in zip(weights, residuals, strict=True))
    np.testing.assert_allclose(mixed, expected, rtol=1.0e-7, atol=1.0e-9)


def test_anderson_weights_sum_to_one() -> None:
    """Mixing identical iterates returns that iterate, whatever the residuals."""
    rng = np.random.default_rng(7)
    iterate = rng.standard_normal((4, 4))
    residuals = [rng.standard_normal((4, 4)) for _ in range(5)]

    mixed = ell.anderson_step([iterate.copy() for _ in range(5)], residuals, m=5)

    np.testing.assert_allclose(mixed, iterate, rtol=1.0e-9, atol=1.0e-12)


def test_anderson_solve_converges_on_the_diiid_configuration(tmp_path: Path) -> None:
    """The DIII-D equilibrium converges under Anderson mixing well inside its iteration limit."""
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "validation" / "diiid_config.json").read_text(encoding="utf-8"))
    config["solver"]["solver_method"] = "anderson"
    path = tmp_path / "diiid_anderson.json"
    path.write_text(json.dumps(config), encoding="utf-8")

    result = FusionKernel(path).solve_equilibrium()

    assert result["converged"] is True
    assert result["iterations"] < 200
    assert result["gs_residual"] < 1.0
