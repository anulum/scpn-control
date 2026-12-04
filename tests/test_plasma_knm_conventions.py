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
