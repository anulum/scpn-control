# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Z3 Petri Net Model Checking

"""Bounded SMT model checking for compiled SCPN Petri-net control logic."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from scpn_control.scpn.formal_verification import (
    AlwaysBounded,
    AlwaysEventuallyMarked,
    CTLFormula,
    EventuallyFires,
    FireLeadsToMarking,
    FormalViolation,
    LTLFormula,
    NeverCoMarked,
    _as_float_marking,
    _as_fraction,
)
from scpn_control.scpn.structure import StochasticPetriNet

SYMBIYOSYS_SYMBOLIC_CONTRACT_VERSION = "scpn-control.symbiyosys-contract.v1"
SYMBIOSYS_SYMBOLIC_CONTRACT_VERSION = SYMBIYOSYS_SYMBOLIC_CONTRACT_VERSION
RTI_CONTRACT_BUDGET_NS = 50.0


@dataclass(frozen=True)
class Z3ModelCheckingReport:
    """Result of a bounded Z3 model-checking obligation."""

    holds: bool
    backend: str
    max_depth: int
    solver_status: str
    violations: list[FormalViolation] = field(default_factory=list)
    checked_specs: list[str] = field(default_factory=list)


def _require_z3() -> Any:
    """Return the ``z3`` module.

    Raises
    ------
    RuntimeError
        The optional z3-solver package is not installed.
    """
    try:
        import z3
    except ModuleNotFoundError as exc:
        raise RuntimeError("Z3 model checking requires the optional z3-solver package") from exc
    return z3


def _z3_fraction(z3: Any, value: Fraction) -> Any:
    """Return ``value`` as an exact z3 real constant."""
    return z3.RealVal(f"{value.numerator}/{value.denominator}")


class Z3BoundedModelChecker:
    """Bounded SMT model checker for compiled ``StochasticPetriNet`` graphs."""

    def __init__(self, net: StochasticPetriNet) -> None:
        """Bind a compiled net and extract its exact transition relation and initial marking.

        Raises
        ------
        RuntimeError
            The net is not compiled.
        ValueError
            An initial marking or arc weight is not finite.
        """
        if not net.is_compiled:
            raise RuntimeError("Net must be compiled before Z3 model checking.")
        if net.W_in is None or net.W_out is None:
            raise RuntimeError("Net must be compiled before Z3 model checking.")
        self.net = net
        self.place_names = net.place_names
        self.transition_names = net.transition_names
        self._place_index = {name: idx for idx, name in enumerate(self.place_names)}
        self._transition_index = {name: idx for idx, name in enumerate(self.transition_names)}
        self._initial = tuple(_as_fraction(value) for value in net.get_initial_marking())
        self._inputs, self._outputs, self._inhibitors = self._extract_transition_relation()

    def prove_marking_bounds(
        self,
        bounds: dict[str, tuple[float, float]],
        *,
        max_depth: int,
        weight_bounds: dict[str, tuple[float, float]] | None = None,
    ) -> Z3ModelCheckingReport:
        """Prove marking bounds by asking Z3 for a reachable counterexample.

        Raises ``RuntimeError`` when z3 is not installed, or when its ``sat`` model
        shows no step outside the bounds.
        """
        self._validate_max_depth(max_depth)
        self._validate_bounds(bounds)
        z3, solver, markings, firings, _idle = self._transition_system(max_depth, weight_bounds=weight_bounds or {})
        violation_terms = []
        fractional_bounds = {
            place: (_as_fraction(lower), _as_fraction(upper)) for place, (lower, upper) in bounds.items()
        }
        for step in range(max_depth + 1):
            for place, (lower, upper) in fractional_bounds.items():
                p_idx = self._place_index[place]
                violation_terms.append(markings[step][p_idx] < _z3_fraction(z3, lower))
                violation_terms.append(markings[step][p_idx] > _z3_fraction(z3, upper))
        solver.add(z3.Or(*violation_terms))
        status = solver.check()
        if status == z3.unsat:
            return Z3ModelCheckingReport(True, "z3", max_depth, "unsat")
        if status != z3.sat:
            return Z3ModelCheckingReport(False, "z3", max_depth, str(status))
        model = solver.model()
        path = self._path_from_model(model, firings, max_depth)
        for step in range(max_depth + 1):
            marking = self._marking_from_model(z3, model, markings[step])
            for place, (lower, upper) in fractional_bounds.items():
                value = Fraction(str(marking[place]))
                if value < lower or value > upper:
                    return Z3ModelCheckingReport(
                        False,
                        "z3",
                        max_depth,
                        "sat",
                        [
                            FormalViolation(
                                property_name="marking_bounds",
                                message=(
                                    f"place {place!r} reached {float(value):.12g} outside "
                                    f"[{float(lower)}, {float(upper)}]"
                                ),
                                marking={key: float(val) for key, val in marking.items()},
                                path=path[:step],
                                place=place,
                            )
                        ],
                    )
        # Unreachable by SMT soundness: a `sat` result on the disjunction of
        # out-of-bounds terms guarantees at least one (step, place) violates, so
        # the loop above always returns. The raise is a fail-closed guard.
        raise RuntimeError("Z3 returned a model without an identifiable marking-bound violation.")

    def verify_temporal_specs(
        self,
        specs: list[AlwaysBounded | EventuallyFires | NeverCoMarked | AlwaysEventuallyMarked | FireLeadsToMarking],
        *,
        max_depth: int,
        weight_bounds: dict[str, tuple[float, float]] | None = None,
    ) -> Z3ModelCheckingReport:
        """Verify supported bounded temporal specifications with Z3."""
        self._validate_max_depth(max_depth)
        checked_weight_bounds = weight_bounds or {}
        checked: list[str] = []
        solver_statuses: list[str] = []
        for spec in specs:
            checked.append(spec.name)
            if isinstance(spec, AlwaysBounded):
                report = self.prove_marking_bounds(
                    spec.bounds, max_depth=max_depth, weight_bounds=checked_weight_bounds
                )
                solver_statuses.append(report.solver_status)
                if not report.holds:
                    return Z3ModelCheckingReport(
                        False,
                        "z3",
                        max_depth,
                        self._aggregate_solver_status(solver_statuses),
                        report.violations,
                        checked,
                    )
            elif isinstance(spec, EventuallyFires):
                report = self._prove_eventually_fires(spec, max_depth=max_depth, weight_bounds=checked_weight_bounds)
                solver_statuses.append(report.solver_status)
                if not report.holds:
                    return Z3ModelCheckingReport(
                        False,
                        "z3",
                        max_depth,
                        self._aggregate_solver_status(solver_statuses),
                        report.violations,
                        checked,
                    )
            elif isinstance(spec, NeverCoMarked):
                report = self._prove_never_comarked(spec, max_depth=max_depth, weight_bounds=checked_weight_bounds)
                solver_statuses.append(report.solver_status)
                if not report.holds:
                    return Z3ModelCheckingReport(
                        False,
                        "z3",
                        max_depth,
                        self._aggregate_solver_status(solver_statuses),
                        report.violations,
                        checked,
                    )
            elif isinstance(spec, FireLeadsToMarking):
                report = self._prove_fire_leads_to_marking(
                    spec, max_depth=max_depth, weight_bounds=checked_weight_bounds
                )
                solver_statuses.append(report.solver_status)
                if not report.holds:
                    return Z3ModelCheckingReport(
                        False,
                        "z3",
                        max_depth,
                        self._aggregate_solver_status(solver_statuses),
                        report.violations,
                        checked,
                    )
            elif isinstance(spec, AlwaysEventuallyMarked):
                report = self._prove_always_eventually_marked(
                    spec, max_depth=max_depth, weight_bounds=checked_weight_bounds
                )
                solver_statuses.append(report.solver_status)
                if not report.holds:
                    return Z3ModelCheckingReport(
                        False,
                        "z3",
                        max_depth,
                        self._aggregate_solver_status(solver_statuses),
                        report.violations,
                        checked,
                    )
            else:
                raise TypeError(f"unsupported temporal specification: {type(spec).__name__}")
        return Z3ModelCheckingReport(
            True,
            "z3",
            max_depth,
            self._aggregate_solver_status(solver_statuses),
            checked_specs=checked,
        )

    def verify_ctl_specs(self, specs: list[CTLFormula], *, max_depth: int) -> Z3ModelCheckingReport:
        """Verify bounded CTL formulas with the Z3 transition relation."""
        temporal_specs: list[
            AlwaysBounded | EventuallyFires | NeverCoMarked | AlwaysEventuallyMarked | FireLeadsToMarking
        ] = [self._compile_ctl_formula(spec) for spec in specs]
        return self.verify_temporal_specs(temporal_specs, max_depth=max_depth)

    def verify_ltl_specs(self, specs: list[LTLFormula], *, max_depth: int) -> Z3ModelCheckingReport:
        """Verify bounded LTL formulas with the Z3 transition relation."""
        temporal_specs: list[
            AlwaysBounded | EventuallyFires | NeverCoMarked | AlwaysEventuallyMarked | FireLeadsToMarking
        ] = [self._compile_ltl_formula(spec) for spec in specs]
        return self.verify_temporal_specs(temporal_specs, max_depth=max_depth)

    def verify_trigger_response_latency(
        self,
        *,
        trigger_transition: str,
        response_transition: str,
        max_latency_ns: float,
        tick_period_ns: float = 10.0,
        max_depth: int,
        weight_bounds: dict[str, tuple[float, float]] | None = None,
    ) -> Z3ModelCheckingReport:
        """Verify a bounded trigger->response latency contract in transition steps.

        The bound is interpreted as:
        at most ``ceil(max_latency_ns / tick_period_ns)`` non-idle transition
        steps from a trigger fire to the first subsequent response fire. Idle
        stalls are intentionally discharged by the separate no-stall SymbiYosys
        contract rather than conflated with trigger-response latency.
        """
        self._require_transition(trigger_transition)
        self._require_transition(response_transition)
        if not math.isfinite(max_latency_ns) or max_latency_ns <= 0.0:
            raise ValueError("max_latency_ns must be finite and > 0")
        if max_latency_ns > RTI_CONTRACT_BUDGET_NS:
            raise ValueError("max_latency_ns must not exceed 50.0 ns contract budget")
        if not math.isfinite(tick_period_ns) or tick_period_ns <= 0.0:
            raise ValueError("tick_period_ns must be finite and > 0")
        max_latency_steps = int(math.ceil(max_latency_ns / tick_period_ns))
        if max_latency_steps < 1:
            raise ValueError("computed latency window must be >= 1")
        self._validate_max_depth(max_depth)
        if max_depth < max_latency_steps:
            raise ValueError("max_depth must be >= ceil(max_latency_ns / tick_period_ns)")

        z3, solver, markings, firings, idle = self._transition_system(max_depth, weight_bounds=weight_bounds or {})
        t_idx = self._transition_index[trigger_transition]
        r_idx = self._transition_index[response_transition]
        checks = []
        for step in range(max_depth):
            deadline = step + max_latency_steps
            if deadline >= max_depth:
                continue
            response_window = [firings[window][r_idx] for window in range(step + 1, deadline + 1)]
            if response_window:  # pragma: no branch - window length >= 1 (max_latency_steps validated); see #129
                non_idle_window = [z3.Not(idle[window]) for window in range(step + 1, deadline + 1)]
                checks.append(z3.And(firings[step][t_idx], *non_idle_window, z3.Not(z3.Or(*response_window))))
        if not checks:
            return Z3ModelCheckingReport(
                False,
                "z3",
                max_depth,
                "sat",
                [
                    FormalViolation(
                        property_name="trigger_response_latency",
                        message="latency horizon exceeds configured depth; cannot discharge within max_depth",
                        marking=_as_float_marking(self.place_names, self._initial),
                        path=[],
                    )
                ],
                ["trigger_response_latency"],
            )
        solver.add(z3.Or(*checks))
        status = solver.check()
        if status == z3.unsat:
            return Z3ModelCheckingReport(True, "z3", max_depth, "unsat", checked_specs=["trigger_response_latency"])
        if status != z3.sat:
            return Z3ModelCheckingReport(
                False, "z3", max_depth, str(status), checked_specs=["trigger_response_latency"]
            )
        model = solver.model()
        path = self._path_from_model(model, firings, max_depth)
        marking = self._marking_from_model(z3, model, markings[min(len(path), max_depth)])
        violation = FormalViolation(
            property_name="trigger_response_latency",
            message=(
                f"transition {trigger_transition!r} can fire without {response_transition!r} "
                f"within {max_latency_steps} steps (tick_period_ns={float(tick_period_ns):.12g})"
            ),
            marking={key: float(val) for key, val in marking.items()},
            path=path,
            transition=trigger_transition,
        )
        return Z3ModelCheckingReport(False, "z3", max_depth, "sat", [violation], ["trigger_response_latency"])

    def _compile_ctl_formula(
        self,
        spec: CTLFormula,
    ) -> AlwaysBounded | EventuallyFires | NeverCoMarked | AlwaysEventuallyMarked:
        """Translate a CTL formula into the temporal specification it names.

        Raises
        ------
        ValueError
            A required parameter is missing or empty, or the operator and target
            combination is not supported.
        """
        label = spec.certificate_name
        if spec.operator == "AG" and spec.target == "marking_bounds":
            bounds = spec.params.get("bounds")
            if not isinstance(bounds, dict):
                raise ValueError(f"CTL formula {spec.name!r} requires marking bounds")
            return AlwaysBounded(label, bounds)
        if spec.operator == "EF" and spec.target == "transition_fires":
            transition = spec.params.get("transition")
            if not isinstance(transition, str) or not transition:
                raise ValueError(f"CTL formula {spec.name!r} requires a transition")
            return EventuallyFires(label, transition)
        if spec.operator == "AG" and spec.target == "not_comarked":
            place_a = spec.params.get("place_a")
            place_b = spec.params.get("place_b")
            if not isinstance(place_a, str) or not isinstance(place_b, str) or not place_a or not place_b:
                raise ValueError(f"CTL formula {spec.name!r} requires two places")
            return NeverCoMarked(label, place_a, place_b, threshold=float(spec.params.get("threshold", 0.0)))
        if spec.operator == "AG_EF" and spec.target == "marked":
            place = spec.params.get("place")
            if not isinstance(place, str) or not place:
                raise ValueError(f"CTL formula {spec.name!r} requires a place")
            return AlwaysEventuallyMarked(label, place, threshold=float(spec.params.get("threshold", 0.0)))
        raise ValueError(f"unsupported CTL formula combination: {spec.operator}/{spec.target}")

    def _compile_ltl_formula(
        self,
        spec: LTLFormula,
    ) -> AlwaysBounded | EventuallyFires | FireLeadsToMarking:
        """Translate a bounded LTL formula into the temporal specification it names.

        Raises
        ------
        ValueError
            A required parameter is missing or empty, or the operator and target
            combination is not supported.
        """
        label = spec.certificate_name
        if spec.operator == "G" and spec.target == "marking_bounds":
            bounds = spec.params.get("bounds")
            if not isinstance(bounds, dict):
                raise ValueError(f"LTL formula {spec.name!r} requires marking bounds")
            return AlwaysBounded(label, bounds)
        if spec.operator == "F" and spec.target == "transition_fires":
            transition = spec.params.get("transition")
            if not isinstance(transition, str) or not transition:
                raise ValueError(f"LTL formula {spec.name!r} requires a transition")
            return EventuallyFires(label, transition)
        if spec.operator == "G_implies_F" and spec.target == "fire_leads_to_marking":
            trigger = spec.params.get("trigger_transition")
            target = spec.params.get("target_place")
            if not isinstance(trigger, str) or not isinstance(target, str) or not trigger or not target:
                raise ValueError(f"LTL formula {spec.name!r} requires trigger transition and target place")
            return FireLeadsToMarking(
                label,
                trigger,
                target,
                threshold=float(spec.params.get("threshold", 0.0)),
                within=int(spec.params.get("within", 1)),
            )
        raise ValueError(f"unsupported LTL formula combination: {spec.operator}/{spec.target}")

    def _prove_eventually_fires(
        self, spec: EventuallyFires, *, max_depth: int, weight_bounds: dict[str, tuple[float, float]] | None = None
    ) -> Z3ModelCheckingReport:
        """Ask z3 for a path of at most ``max_depth`` steps on which the transition fires.

        ``sat`` proves the property. Otherwise the report carries a violation at
        the initial marking.

        Raises
        ------
        ValueError
            The transition is unknown, or a weight bound other than exactly one is
            declared.
        RuntimeError
            z3 is not installed.
        """
        self._require_transition(spec.transition)
        validated_bounds = self._validate_weight_bounds(weight_bounds or {})
        non_unit_bounds = sorted(
            transition for transition, bounds in validated_bounds.items() if bounds != (Fraction(1), Fraction(1))
        )
        if non_unit_bounds:
            raise ValueError(
                "EventuallyFires requires exact unit transition weights; "
                f"non-unit bounds declared for: {', '.join(non_unit_bounds)}"
            )
        z3, solver, markings, firings, _idle = self._transition_system(max_depth, weight_bounds=weight_bounds or {})
        t_idx = self._transition_index[spec.transition]
        solver.add(z3.Or(*(firings[step][t_idx] for step in range(max_depth))))
        status = solver.check()
        if status == z3.sat:
            return Z3ModelCheckingReport(True, "z3", max_depth, "sat", checked_specs=[spec.name])
        violation = FormalViolation(
            property_name=spec.name,
            message=f"transition {spec.transition!r} cannot fire within depth {max_depth}",
            marking=_as_float_marking(self.place_names, self._initial),
            path=[],
            transition=spec.transition,
        )
        return Z3ModelCheckingReport(False, "z3", max_depth, str(status), [violation], [spec.name])

    def _prove_never_comarked(
        self, spec: NeverCoMarked, *, max_depth: int, weight_bounds: dict[str, tuple[float, float]] | None = None
    ) -> Z3ModelCheckingReport:
        """Ask z3 for a bounded path on which both places exceed the threshold at one step.

        ``unsat`` proves the property. ``sat`` yields a violation with the path up
        to the first co-marked step, and any other solver status is reported as not
        proved.

        Raises
        ------
        ValueError
            A place is unknown or the threshold is not finite.
        RuntimeError
            z3 is not installed, or its ``sat`` model shows no co-marked step.
        """
        self._require_place(spec.place_a)
        self._require_place(spec.place_b)
        z3, solver, markings, firings, _idle = self._transition_system(max_depth, weight_bounds=weight_bounds or {})
        threshold = _as_fraction(spec.threshold)
        ia = self._place_index[spec.place_a]
        ib = self._place_index[spec.place_b]
        solver.add(
            z3.Or(
                *(
                    z3.And(
                        markings[step][ia] > _z3_fraction(z3, threshold),
                        markings[step][ib] > _z3_fraction(z3, threshold),
                    )
                    for step in range(max_depth + 1)
                )
            )
        )
        status = solver.check()
        if status == z3.unsat:
            return Z3ModelCheckingReport(True, "z3", max_depth, "unsat", checked_specs=[spec.name])
        if status != z3.sat:
            return Z3ModelCheckingReport(False, "z3", max_depth, str(status), checked_specs=[spec.name])
        model = solver.model()
        path = self._path_from_model(model, firings, max_depth)
        for step in range(max_depth + 1):
            marking = self._marking_from_model(z3, model, markings[step])
            if marking[spec.place_a] > threshold and marking[spec.place_b] > threshold:
                violation = FormalViolation(
                    property_name=spec.name,
                    message=(f"places {spec.place_a!r} and {spec.place_b!r} are both above {float(threshold):.12g}"),
                    marking={key: float(val) for key, val in marking.items()},
                    path=path[:step],
                )
                return Z3ModelCheckingReport(False, "z3", max_depth, "sat", [violation], [spec.name])
        # Unreachable by SMT soundness: a `sat` co-marking disjunction guarantees
        # some step has both places above threshold, so the loop returns first.
        raise RuntimeError("Z3 returned a model without an identifiable co-marking violation.")

    def _prove_fire_leads_to_marking(
        self,
        spec: FireLeadsToMarking,
        *,
        max_depth: int,
        weight_bounds: dict[str, tuple[float, float]] | None = None,
    ) -> Z3ModelCheckingReport:
        """Ask z3 for a bounded path on which the trigger fires without a timely response.

        A response is the target place above the threshold within ``within``
        firings after the trigger. A trigger whose response window reaches past
        ``max_depth`` counts as unanswered. ``unsat`` proves the property; ``sat``
        yields a violation with the model's path.

        Raises
        ------
        ValueError
            The transition or place is unknown, ``within`` is not a non-negative
            integer, or the threshold is not finite.
        RuntimeError
            z3 is not installed.
        """
        self._require_transition(spec.trigger_transition)
        self._require_place(spec.target_place)
        if isinstance(spec.within, bool) or int(spec.within) != spec.within or spec.within < 0:
            raise ValueError("FireLeadsToMarking.within must be an integer >= 0")
        z3, solver, markings, firings, _idle = self._transition_system(max_depth, weight_bounds=weight_bounds or {})
        t_idx = self._transition_index[spec.trigger_transition]
        p_idx = self._place_index[spec.target_place]
        threshold = _as_fraction(spec.threshold)
        violation_terms = []
        for step in range(max_depth):
            deadline = step + int(spec.within) + 1
            if deadline > max_depth:
                violation_terms.append(firings[step][t_idx])
                continue
            response_window = [
                markings[future][p_idx] > _z3_fraction(z3, threshold) for future in range(step + 1, deadline + 1)
            ]
            violation_terms.append(z3.And(firings[step][t_idx], z3.Not(z3.Or(*response_window))))
        solver.add(z3.Or(*violation_terms))
        status = solver.check()
        if status == z3.unsat:
            return Z3ModelCheckingReport(True, "z3", max_depth, "unsat", checked_specs=[spec.name])
        if status != z3.sat:
            return Z3ModelCheckingReport(False, "z3", max_depth, str(status), checked_specs=[spec.name])
        model = solver.model()
        path = self._path_from_model(model, firings, max_depth)
        marking = self._marking_from_model(z3, model, markings[min(len(path), max_depth)])
        violation = FormalViolation(
            property_name=spec.name,
            message=(
                f"transition {spec.trigger_transition!r} is not followed by place "
                f"{spec.target_place!r} above {float(threshold):.12g} within {int(spec.within)} firings"
            ),
            marking={key: float(val) for key, val in marking.items()},
            path=path,
            transition=spec.trigger_transition,
            place=spec.target_place,
        )
        return Z3ModelCheckingReport(False, "z3", max_depth, "sat", [violation], [spec.name])

    def _prove_always_eventually_marked(
        self,
        spec: AlwaysEventuallyMarked,
        *,
        max_depth: int,
        weight_bounds: dict[str, tuple[float, float]] | None = None,
    ) -> Z3ModelCheckingReport:
        """Ask z3 for a bounded path on which the place never exceeds the threshold.

        ``unsat`` proves that every bounded path marks the place above the
        threshold at some step; ``sat`` yields a violation with the model's path.

        Raises
        ------
        ValueError
            The place is unknown or the threshold is not finite.
        RuntimeError
            z3 is not installed.
        """
        self._require_place(spec.place)
        z3, solver, markings, firings, _idle = self._transition_system(max_depth, weight_bounds=weight_bounds or {})
        p_idx = self._place_index[spec.place]
        threshold = _as_fraction(spec.threshold)
        solver.add(z3.And(*(markings[step][p_idx] <= _z3_fraction(z3, threshold) for step in range(max_depth + 1))))
        status = solver.check()
        if status == z3.unsat:
            return Z3ModelCheckingReport(True, "z3", max_depth, "unsat", checked_specs=[spec.name])
        if status != z3.sat:
            return Z3ModelCheckingReport(False, "z3", max_depth, str(status), checked_specs=[spec.name])
        model = solver.model()
        path = self._path_from_model(model, firings, max_depth)
        marking = self._marking_from_model(z3, model, markings[min(len(path), max_depth)])
        violation = FormalViolation(
            property_name=spec.name,
            message=f"place {spec.place!r} is not marked above {float(threshold):.12g} on a bounded path",
            marking={key: float(val) for key, val in marking.items()},
            path=path,
            place=spec.place,
        )
        return Z3ModelCheckingReport(False, "z3", max_depth, "sat", [violation], [spec.name])

    def _transition_system(
        self, max_depth: int, *, weight_bounds: dict[str, tuple[float, float]] | None = None
    ) -> tuple[Any, Any, list[list[Any]], list[list[Any]], list[Any]]:
        """Encode ``max_depth`` steps of the net as z3 constraints.

        Markings are non-negative reals starting at the initial marking. At each
        step exactly one transition fires or the step is idle. An idle step keeps
        the marking; a firing needs its inputs and its inhibitors below threshold,
        both scaled by the step's transition weight, and adds the weighted output
        minus input. Weights lie within their bounds, which default to exactly one.

        Returns
        -------
        tuple
            ``(z3, solver, markings, firings, idle)``: the module, the solver and
            the per-step marking, firing and idle variables.

        Raises
        ------
        ValueError
            A weight bound is invalid.
        RuntimeError
            z3 is not installed.
        """
        z3 = _require_z3()
        solver = z3.Solver()
        validated_bounds = self._validate_weight_bounds(weight_bounds or {})
        markings = [
            [z3.Real(f"m_{step}_{place_idx}") for place_idx in range(len(self.place_names))]
            for step in range(max_depth + 1)
        ]
        firings = [
            [z3.Bool(f"fire_{step}_{transition_idx}") for transition_idx in range(len(self.transition_names))]
            for step in range(max_depth)
        ]
        idle = [z3.Bool(f"idle_{step}") for step in range(max_depth)]
        for p_idx, value in enumerate(self._initial):
            solver.add(markings[0][p_idx] == _z3_fraction(z3, value))
        for step in range(max_depth + 1):
            for p_idx in range(len(self.place_names)):
                solver.add(markings[step][p_idx] >= _z3_fraction(z3, Fraction(0)))
        for step in range(max_depth):
            weights = {
                t_idx: z3.Real(f"weight_{step}_{transition}") for transition, t_idx in self._transition_index.items()
            }
            for transition, t_idx in self._transition_index.items():
                lower, upper = validated_bounds.get(transition, (Fraction(1), Fraction(1)))
                solver.add(weights[t_idx] >= _z3_fraction(z3, lower))
                solver.add(weights[t_idx] <= _z3_fraction(z3, upper))
                solver.add(weights[t_idx] >= 0)
            solver.add(
                z3.PbEq(
                    [(idle[step], 1), *((firings[step][t_idx], 1) for t_idx in range(len(self.transition_names)))], 1
                )
            )
            solver.add(
                z3.Implies(
                    idle[step],
                    z3.And(
                        *(markings[step + 1][p_idx] == markings[step][p_idx] for p_idx in range(len(self.place_names)))
                    ),
                )
            )
            for transition, t_idx in self._transition_index.items():
                transition_weight = weights[t_idx]
                constraints = []
                for p_idx, amount in self._inputs[t_idx].items():
                    constraints.append(markings[step][p_idx] >= transition_weight * _z3_fraction(z3, amount))
                for p_idx, threshold in self._inhibitors[t_idx].items():
                    constraints.append(markings[step][p_idx] < transition_weight * _z3_fraction(z3, threshold))
                for p_idx in range(len(self.place_names)):
                    base_delta = self._outputs[t_idx].get(p_idx, Fraction(0)) - self._inputs[t_idx].get(
                        p_idx, Fraction(0)
                    )
                    constraints.append(
                        markings[step + 1][p_idx]
                        == markings[step][p_idx] + (transition_weight * _z3_fraction(z3, base_delta))
                    )
                solver.add(z3.Implies(firings[step][t_idx], z3.And(*constraints)))
        return z3, solver, markings, firings, idle

    def build_symbiyosys_contract(
        self,
        *,
        max_depth: int,
        weight_bounds: dict[str, tuple[float, float]] | None = None,
        trigger_transition: str | None = None,
        response_transition: str | None = None,
        max_latency_ns: float = 50.0,
        tick_period_ns: float = 10.0,
        no_stall_window_ns: float = 50.0,
    ) -> dict[str, str]:
        """Build a bounded symbolic contract for SymbiYosys/SMTBMC review.

        The emitted contract uses `assume` bounds for hot-swappable transition
        weights and `assert` obligations for bounded trigger->response latency and
        bounded non-stall progression.
        """
        self._validate_max_depth(max_depth)
        validated_bounds = self._validate_weight_bounds(weight_bounds or {})
        if trigger_transition is not None:
            self._require_transition(trigger_transition)
        if response_transition is not None:
            self._require_transition(response_transition)
        if (trigger_transition is None) ^ (response_transition is None):
            raise ValueError("trigger_transition and response_transition must be provided together")
        if not math.isfinite(max_latency_ns) or max_latency_ns <= 0.0:
            raise ValueError("max_latency_ns must be finite and > 0")
        if max_latency_ns > RTI_CONTRACT_BUDGET_NS:
            raise ValueError("max_latency_ns must not exceed 50.0 ns contract budget")
        if not math.isfinite(no_stall_window_ns) or no_stall_window_ns <= 0.0:
            raise ValueError("no_stall_window_ns must be finite and > 0")
        if no_stall_window_ns > RTI_CONTRACT_BUDGET_NS:
            raise ValueError("no_stall_window_ns must not exceed 50.0 ns contract budget")
        if not math.isfinite(tick_period_ns) or tick_period_ns <= 0.0:
            raise ValueError("tick_period_ns must be finite and > 0")
        max_latency_steps = max(1, int(math.ceil(max_latency_ns / tick_period_ns)))
        no_stall_steps = max(1, int(math.ceil(no_stall_window_ns / tick_period_ns)))
        if max_depth < max_latency_steps:
            raise ValueError("max_depth must be >= ceil(max_latency_ns / tick_period_ns)")
        if max_depth < no_stall_steps:
            raise ValueError("max_depth must be >= ceil(no_stall_window_ns / tick_period_ns)")

        def _as_smt_real(value: Fraction) -> str:
            """Return ``value`` as an SMT-LIB rational term."""
            return f"(/ {int(value.numerator)} {int(value.denominator)})"

        def _format_asserted_weight_assumption(step: int, transition: str, lower: Fraction, upper: Fraction) -> None:
            """Append the SMT-LIB assumptions that bound one step's transition weight."""
            weight_symbol = f"weight_{step}_{transition}"
            smt2_lines.append(f"(assume (>= {weight_symbol} {_as_smt_real(lower)}))")
            smt2_lines.append(f"(assume (<= {weight_symbol} {_as_smt_real(upper)}))")

        smt2_lines: list[str] = ["(set-logic QF_NRA)"]
        for step in range(max_depth + 1):
            for p_idx in range(len(self.place_names)):
                smt2_lines.append(f"(declare-fun m_{step}_{p_idx} () Real)")
            if step < max_depth:
                smt2_lines.append(f"(declare-fun idle_{step} () Bool)")
                for t_idx, transition in enumerate(self.transition_names):
                    smt2_lines.append(f"(declare-fun fire_{step}_{transition} () Bool)")
                    smt2_lines.append(f"(declare-fun weight_{step}_{transition} () Real)")

        for p_idx, value in enumerate(self._initial):
            smt2_lines.append(f"(assert (= m_0_{p_idx} {_as_smt_real(value)}))")

        for step in range(max_depth + 1):
            for p_idx in range(len(self.place_names)):
                smt2_lines.append(f"(assert (>= m_{step}_{p_idx} 0.0))")

        for step in range(max_depth):
            firing_terms = [f"fire_{step}_{transition}" for transition in self.transition_names]
            if firing_terms:  # pragma: no branch - a valid compiled net always has >=1 transition; see #129
                smt2_lines.append(f"(assert (or idle_{step} {' '.join(firing_terms)}))")
                for left_idx, left in enumerate(firing_terms):
                    for right in firing_terms[left_idx + 1 :]:
                        smt2_lines.append(f"(assert (not (and {left} {right})))")

            transition_names = list(self._transition_index.keys())
            for transition in transition_names:
                t_idx = self._transition_index[transition]
                transition_weight = f"weight_{step}_{transition}"
                lower, upper = validated_bounds[transition]
                _format_asserted_weight_assumption(step, transition, lower, upper)

                for p_idx, amount in self._inputs[t_idx].items():
                    amount_expr = _as_smt_real(amount)
                    smt2_lines.append(
                        f"(assert (=> fire_{step}_{transition} (>= m_{step}_{p_idx} (* {transition_weight} {amount_expr})))"
                    )
                for p_idx, threshold in self._inhibitors[t_idx].items():
                    threshold_expr = _as_smt_real(threshold)
                    smt2_lines.append(
                        f"(assert (=> fire_{step}_{transition} (< m_{step}_{p_idx} (* {transition_weight} {threshold_expr})))"
                    )
                for p_idx in range(len(self.place_names)):
                    input_delta = self._inputs[t_idx].get(p_idx, Fraction(0))
                    output_delta = self._outputs[t_idx].get(p_idx, Fraction(0))
                    delta_expr = _as_smt_real(output_delta - input_delta)
                    smt2_lines.append(
                        f"(assert (=> fire_{step}_{transition} (= m_{step + 1}_{p_idx} "
                        f"(+ m_{step}_{p_idx} (* {transition_weight} {delta_expr}))))"
                    )
            for p_idx in range(len(self.place_names)):
                smt2_lines.append(f"(assert (=> idle_{step} (= m_{step + 1}_{p_idx} m_{step}_{p_idx})))")

        if trigger_transition is not None and response_transition is not None:
            t_idx = self._transition_index[trigger_transition]
            r_idx = self._transition_index[response_transition]
            for step in range(max_depth - max_latency_steps + 1):
                response_window_start = step + 1
                response_window_end = min(max_depth, step + max_latency_steps + 1)
                response_window = " ".join(
                    f"fire_{idx}_{self.transition_names[r_idx]}"
                    for idx in range(response_window_start, response_window_end)
                )
                if response_window:
                    smt2_lines.append(
                        f"(assert (=> fire_{step}_{self.transition_names[t_idx]} (or {response_window})))"
                    )
                else:
                    smt2_lines.append(f"(assert (not fire_{step}_{self.transition_names[t_idx]}))")

        for step in range(max_depth - no_stall_steps + 1):
            stall_window = " ".join(f"idle_{step + offset}" for offset in range(no_stall_steps))
            smt2_lines.append(f"(assert (not (and {stall_window})))")

        smt2_lines.append("(check-sat)")
        smt2_body = "\n".join(line for line in smt2_lines if line.strip())
        sby_config = "\n".join(
            [
                "[options]",
                "mode bmc",
                f"depth {max_depth}",
                "append 1",
                "",
                "[engines]",
                "smtbmc",
                "",
                "[script]",
                "read_smt2 contract.smt2",
                "prep -top top",
                "flatten",
                "bmc",
                "",
                "[files]",
                "contract.smt2",
            ]
        )
        metadata = json.dumps(
            {
                "schema_version": SYMBIYOSYS_SYMBOLIC_CONTRACT_VERSION,
                "rti_contract_budget_ns": RTI_CONTRACT_BUDGET_NS,
                "max_depth": max_depth,
                "tick_period_ns": tick_period_ns,
                "max_latency_ns": max_latency_ns,
                "no_stall_window_ns": no_stall_window_ns,
                "trigger_transition": trigger_transition,
                "response_transition": response_transition,
                "weight_bounds": {k: [float(lo), float(hi)] for k, (lo, hi) in validated_bounds.items()},
            },
            sort_keys=True,
            allow_nan=False,
        )
        return {
            "sby": sby_config,
            "smt2": smt2_body,
            "metadata": metadata,
        }

    def _path_from_model(self, model: Any, firings: list[list[Any]], max_depth: int) -> list[str]:
        """Return the transitions the model fires, in step order; idle steps add nothing."""
        path: list[str] = []
        for step in range(max_depth):
            for transition, t_idx in self._transition_index.items():
                if bool(model.evaluate(firings[step][t_idx], model_completion=True)):
                    path.append(transition)
                    break
        return path

    def _marking_from_model(self, z3: Any, model: Any, marking_vars: list[Any]) -> dict[str, Fraction]:
        """Return the model's values of one step's marking variables as exact fractions."""
        marking: dict[str, Fraction] = {}
        for place, variable in zip(self.place_names, marking_vars, strict=True):
            value = model.evaluate(variable, model_completion=True)
            # The transition relation is linear over the rationals, so a sound model is rational;
            # anything else fails closed instead of being parsed from its printed decimal form.
            if not z3.is_rational_value(value):
                raise RuntimeError(
                    f"Z3 returned a non-rational value {value} for place {place!r}; "
                    "markings are linear over the rationals."
                )
            marking[place] = Fraction(value.numerator_as_long(), value.denominator_as_long())
        return marking

    def _extract_transition_relation(
        self,
    ) -> tuple[list[dict[int, Fraction]], list[dict[int, Fraction]], list[dict[int, Fraction]]]:
        """Return per-transition input, output and inhibitor weights as exact fractions.

        Place-to-transition arcs are inputs, or inhibitors when flagged or
        negative; transition-to-place arcs are outputs. Parallel arcs add up.
        """
        inputs: list[dict[int, Fraction]] = [dict() for _ in self.transition_names]
        outputs: list[dict[int, Fraction]] = [dict() for _ in self.transition_names]
        inhibitors: list[dict[int, Fraction]] = [dict() for _ in self.transition_names]
        # The verifier is a trusted SCPN peer and reads the net's arcs directly.
        for source, target, weight, is_inhibitor in self.net._arcs:
            amount = _as_fraction(abs(weight))
            if source in self._place_index:
                t_idx = self._transition_index[target]
                p_idx = self._place_index[source]
                if is_inhibitor or weight < 0.0:
                    inhibitors[t_idx][p_idx] = amount
                else:
                    inputs[t_idx][p_idx] = inputs[t_idx].get(p_idx, Fraction(0)) + amount
            else:
                t_idx = self._transition_index[source]
                p_idx = self._place_index[target]
                outputs[t_idx][p_idx] = outputs[t_idx].get(p_idx, Fraction(0)) + amount
        return inputs, outputs, inhibitors

    def _validate_bounds(self, bounds: dict[str, tuple[float, float]]) -> None:
        """Check that the bounds are non-empty, name known places and are finite and ordered.

        Raises
        ------
        ValueError
            The bounds are empty, name an unknown place, have a lower bound above
            the upper one, or hold a non-finite value.
        """
        if not bounds:
            raise ValueError("marking bounds must not be empty")
        for place, (lower, upper) in bounds.items():
            self._require_place(place)
            if lower > upper:
                raise ValueError(f"lower bound exceeds upper bound for place {place!r}")
            _as_fraction(lower)
            _as_fraction(upper)

    def _validate_weight_bounds(
        self, weight_bounds: dict[str, tuple[float, float]]
    ) -> dict[str, tuple[Fraction, Fraction]]:
        """Return exact weight bounds for every transition, defaulting to exactly one.

        Raises
        ------
        ValueError
            A bound names an unknown transition, has a lower value above the upper
            one, holds a non-finite value or has a negative lower value.
        """
        normalized: dict[str, tuple[Fraction, Fraction]] = {}
        for transition in self.transition_names:
            normalized[transition] = (Fraction(1), Fraction(1))
        for transition, (lower, upper) in weight_bounds.items():
            self._require_transition(transition)
            if lower > upper:
                raise ValueError(f"weight bound lower exceeds upper bound for transition {transition!r}")
            normalized[transition] = (_as_fraction(lower), _as_fraction(upper))
            if normalized[transition][0] < 0:
                raise ValueError(f"weight bound for transition {transition!r} must be non-negative")
        return normalized

    @staticmethod
    def _validate_max_depth(max_depth: int) -> None:
        """Check that ``max_depth`` is a non-negative integer and not a bool.

        Raises
        ------
        ValueError
            The depth is a bool, not an integer value, or negative.
        """
        if isinstance(max_depth, bool) or int(max_depth) != max_depth or max_depth < 0:
            raise ValueError("max_depth must be an integer >= 0")

    @staticmethod
    def _aggregate_solver_status(statuses: list[str]) -> str:
        """Return ``not-run`` for no checks, the shared status when all agree, else ``mixed``."""
        if not statuses:
            return "not-run"
        first = statuses[0]
        if all(status == first for status in statuses):
            return first
        return "mixed"

    def _require_place(self, place: str) -> None:
        """Check that ``place`` is a place of the net.

        Raises
        ------
        ValueError
            The place is unknown.
        """
        if place not in self._place_index:
            raise ValueError(f"unknown place {place!r}")

    def _require_transition(self, transition: str) -> None:
        """Check that ``transition`` is a transition of the net.

        Raises
        ------
        ValueError
            The transition is unknown.
        """
        if transition not in self._transition_index:
            raise ValueError(f"unknown transition {transition!r}")
