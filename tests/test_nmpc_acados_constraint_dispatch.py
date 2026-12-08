# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — NMPC acados constraint-bound dispatch tests
"""Dispatch of acados stage fields between ``constraints_set`` and ``set``.

Real acados solvers take the nonlinear-constraint bounds ``lh`` and ``uh``
through ``constraints_set`` and reject them in ``set``. Solvers that expose
no ``constraints_set`` receive every field through ``set``.
"""

from __future__ import annotations

import numpy as np
import pytest

from scpn_control._typing import FloatArray
from scpn_control.control.nmpc_acados import NMPCAcados


class _RecordingSolver:
    """Record which acados entry point received each stage field."""

    def __init__(self) -> None:
        """Start with no recorded calls."""
        self.calls: list[tuple[str, int, str, list[float]]] = []

    def set(self, stage: int, field: str, value: FloatArray) -> None:
        """Record a field set through the general setter."""
        self.calls.append(("set", stage, field, value.tolist()))


class _ConstraintAwareSolver(_RecordingSolver):
    """A solver that, like acados, has a dedicated constraint-bound setter."""

    def constraints_set(self, stage: int, field: str, value: FloatArray) -> None:
        """Record a field set through the constraint setter."""
        self.calls.append(("constraints_set", stage, field, value.tolist()))


class _RejectingConstraintSolver(_RecordingSolver):
    """A solver whose constraint setter fails."""

    def constraints_set(self, stage: int, field: str, value: FloatArray) -> None:
        """Refuse every constraint bound."""
        raise ValueError(f"bad bound {field}")


@pytest.mark.parametrize("field", ["lh", "uh"])
def test_constraint_bounds_go_through_constraints_set(field: str) -> None:
    """Nonlinear-constraint bounds use ``constraints_set`` when the solver has it."""
    solver = _ConstraintAwareSolver()

    NMPCAcados._acados_set(solver, 2, field, np.array([0.5, -0.25]))

    assert solver.calls == [("constraints_set", 2, field, [0.5, -0.25])]


@pytest.mark.parametrize("field", ["x", "u", "yref", "lbu", "ubu", "lbx", "ubx"])
def test_other_fields_go_through_set_on_a_constraint_aware_solver(field: str) -> None:
    """Every field other than ``lh``/``uh`` uses ``set`` even when ``constraints_set`` exists."""
    solver = _ConstraintAwareSolver()

    NMPCAcados._acados_set(solver, 1, field, np.array([1.0]))

    assert solver.calls == [("set", 1, field, [1.0])]


def test_constraint_bounds_go_through_set_without_constraints_set() -> None:
    """A solver without ``constraints_set`` takes the bounds through ``set``."""
    solver = _RecordingSolver()

    NMPCAcados._acados_set(solver, 0, "lh", np.array([-1.0]))
    NMPCAcados._acados_set(solver, 0, "uh", np.array([1.0]))

    assert solver.calls == [("set", 0, "lh", [-1.0]), ("set", 0, "uh", [1.0])]


def test_a_failing_constraint_setter_is_reported_with_stage_and_field() -> None:
    """A fault in ``constraints_set`` surfaces as the backend error naming field and stage."""
    solver = _RejectingConstraintSolver()

    with pytest.raises(RuntimeError, match=r"^acados backend failed while setting uh at stage 3\.$") as info:
        NMPCAcados._acados_set(solver, 3, "uh", np.array([1.0]))

    assert isinstance(info.value.__cause__, ValueError)
    assert solver.calls == []
