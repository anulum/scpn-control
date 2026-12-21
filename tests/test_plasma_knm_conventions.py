# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Test Plasma Knm documented conventions.

"""Pin the coupling direction and the mode scope that ``phase.plasma_knm`` documents."""

from __future__ import annotations

import numpy as np
import pytest

from scpn_control.phase.knm import KnmSpec
from scpn_control.phase.plasma_knm import build_knm_plasma
from scpn_control.phase.upde import UPDESystem

_MODES = ("baseline", "elm", "ntm", "sawtooth", "hybrid")


@pytest.mark.parametrize("layers", [1, 2, 3, 4, 5, 6, 7])
def test_reduced_hierarchies_give_the_baseline_matrix_for_every_mode(layers: int) -> None:
    """For one to seven layers no mode bias applies."""
    baseline = build_knm_plasma(mode="baseline", L=layers).K
    for mode in _MODES:
        assert np.array_equal(build_knm_plasma(mode=mode, L=layers).K, baseline)


@pytest.mark.parametrize("layers", [8, 16])
def test_full_hierarchies_give_five_distinct_mode_matrices(layers: int) -> None:
    """At eight and sixteen layers each mode gives its own matrix."""
    matrices = {build_knm_plasma(mode=mode, L=layers).K.tobytes() for mode in _MODES}
    assert len(matrices) == len(_MODES)


def test_row_is_source_and_column_is_target_in_upde_step() -> None:
    """K[0, 1] couples layer 0 into layer 1: only layer 1 moves, and the transpose moves layer 0."""
    theta = [np.array([0.5]), np.array([0.0])]
    omega = [np.zeros(1), np.zeros(1)]
    directed = np.zeros((2, 2))
    directed[0, 1] = 1.0
    out = UPDESystem(spec=KnmSpec(K=directed), dt=0.1, psi_mode="external").step(theta, omega, psi_driver=0.0)
    assert out["theta1"][0][0] == 0.5
    assert out["theta1"][1][0] > 0.0
    transposed = UPDESystem(spec=KnmSpec(K=directed.T), dt=0.1, psi_mode="external").step(theta, omega, psi_driver=0.0)
    assert transposed["theta1"][1][0] == 0.0
    assert transposed["theta1"][0][0] < 0.5


@pytest.mark.parametrize("wrap", [True, False])
@pytest.mark.parametrize("pac_gamma", [0.0, 0.8])
def test_equal_and_unequal_layer_sizes_give_the_same_directed_dynamics(pac_gamma: float, wrap: bool) -> None:
    """Asymmetric coupling, lags and phase wrapping act alike with and without the native kernel.

    With the native extension installed, layers of one size run in Rust. One more,
    uncoupled layer of another size keeps the whole system on the NumPy path.
    """
    rng = np.random.default_rng(20261221)
    layers, size = 4, 6
    coupling = rng.uniform(0.1, 1.0, (layers, layers))
    lags = rng.uniform(-0.6, 0.6, (layers, layers))
    zeta = rng.uniform(0.1, 0.5, layers)
    theta = list(rng.uniform(-np.pi, np.pi, (layers, size)))
    omega = list(rng.normal(scale=400.0, size=(layers, size)))
    equal = UPDESystem(spec=KnmSpec(K=coupling, alpha=lags, zeta=zeta), dt=0.01, psi_mode="external", wrap=wrap)
    wider = KnmSpec(K=np.pad(coupling, (0, 1)), alpha=np.pad(lags, (0, 1)), zeta=np.pad(zeta, (0, 1)))
    unequal = UPDESystem(spec=wider, dt=0.01, psi_mode="external", wrap=wrap)
    first = equal.step(theta, omega, psi_driver=0.3, pac_gamma=pac_gamma)
    second = unequal.step([*theta, np.zeros(2)], [*omega, np.zeros(2)], psi_driver=0.3, pac_gamma=pac_gamma)
    np.testing.assert_allclose(first["dtheta"], second["dtheta"][:layers], rtol=0.0, atol=1e-11)
    np.testing.assert_allclose(first["theta1"], second["theta1"][:layers], rtol=0.0, atol=1e-12)
    assert (np.max(np.abs(first["theta1"])) > np.pi) is not wrap
