# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Z3 Model-Checker Fail-Closed Guard Tests
"""The Z3 bounded model checker fails closed when a solver model cannot be explained.

A ``sat`` answer must come with a model whose markings show the violation; a
model that shows none, or that carries a non-rational marking, raises
instead of being reported as a proof or a counterexample.
"""

from __future__ import annotations

import re
from fractions import Fraction
from typing import Any

import pytest
import z3

from scpn_control.scpn.formal_verification import NeverCoMarked
from scpn_control.scpn.structure import StochasticPetriNet
from scpn_control.scpn.z3_model_checking import Z3BoundedModelChecker


def _transfer_net() -> StochasticPetriNet:
    """Return a net that moves one token from ``source`` to ``sink``."""
    net = StochasticPetriNet()
    net.add_place("source", initial_tokens=1.0)
    net.add_place("sink", initial_tokens=0.0)
    net.add_transition("move", threshold=1.0)
    net.add_arc("source", "move", weight=1.0)
    net.add_arc("move", "sink", weight=1.0)
    net.compile()
    return net


def _uniform_markings(checker: Z3BoundedModelChecker, monkeypatch: pytest.MonkeyPatch, tokens: int) -> list[int]:
    """Make every model marking read as the same token count, as an unsound solver model might."""
    calls: list[int] = []

    def uniform_marking(z3: Any, model: Any, marking_vars: list[Any]) -> dict[str, Fraction]:
        """Return the same marking for every place and step."""
        calls.append(len(marking_vars))
        return dict.fromkeys(checker.place_names, Fraction(tokens))

    monkeypatch.setattr(checker, "_marking_from_model", uniform_marking)
    return calls


def test_marking_bounds_fail_closed_on_a_model_without_a_violation(monkeypatch: pytest.MonkeyPatch) -> None:
    """A ``sat`` bound query whose model stays in bounds raises rather than reporting a result."""
    checker = Z3BoundedModelChecker(_transfer_net())
    calls = _uniform_markings(checker, monkeypatch, 0)

    with pytest.raises(RuntimeError, match=r"^Z3 returned a model without an identifiable marking-bound violation\.$"):
        checker.prove_marking_bounds({"sink": (0.0, 0.5)}, max_depth=2)

    assert calls == [2, 2, 2]


def test_co_marking_fails_closed_on_a_model_without_a_co_marked_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """A ``sat`` co-marking query whose model never co-marks raises rather than reporting a result."""
    checker = Z3BoundedModelChecker(_transfer_net())
    calls = _uniform_markings(checker, monkeypatch, -5)

    with pytest.raises(RuntimeError, match=r"^Z3 returned a model without an identifiable co-marking violation\.$"):
        checker.verify_temporal_specs([NeverCoMarked("co_marked", "source", "sink", threshold=-1.0)], max_depth=2)

    assert calls == [2, 2, 2]


def test_a_non_rational_marking_fails_closed() -> None:
    """A real algebraic Z3 value raises and names the place instead of being approximated."""
    checker = Z3BoundedModelChecker(_transfer_net())
    root = z3.Real("root")
    solver = z3.Solver()
    solver.add(root * root == 2, root > 0)
    assert solver.check() == z3.sat
    model = solver.model()
    printed = str(model.evaluate(root, model_completion=True))
    assert printed.endswith("?")
    message = f"Z3 returned a non-rational value {printed} for place 'source'; markings are linear over the rationals."

    with pytest.raises(RuntimeError, match=f"^{re.escape(message)}$"):
        checker._marking_from_model(z3, model, [root, root])


def test_rational_markings_are_read_exactly() -> None:
    """A real bounded counterexample still reports exact rational markings."""
    report = Z3BoundedModelChecker(_transfer_net()).prove_marking_bounds({"sink": (0.0, 0.5)}, max_depth=2)

    assert report.holds is False
    assert report.solver_status == "sat"
    assert report.violations[0].marking["sink"] == 1.0
