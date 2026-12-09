# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Volt-second core contract tests
"""Exact values, domains and error messages of the volt-second core.

The flux budget, the Ejima startup flux, the resistive ramp flux, the flat-top
duration and the linear ramp planner are checked against values computed by
hand from the published formulas. Each input-domain refusal is checked with its
exact message, so a refusal raised by a later, different check cannot pass for
the intended one. The profile validators are reached through the public
bootstrap-current proxy.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from scpn_control.control.volt_second_core import C_EJIMA, MU_0, FluxBudget, VoltSecondOptimizer
from scpn_control.control.volt_second_profiles import BootstrapCurrentEstimate


def _budget() -> FluxBudget:
    """Return a 100 Vs budget with 1 µH inductance and 1 µΩ resistance."""
    return FluxBudget(Phi_CS_Vs=100.0, L_plasma_uH=1.0, R_plasma_uOhm=1.0)


def _bootstrap(**overrides: Any) -> float:
    """Call the bootstrap proxy on a valid three-point profile with overrides."""
    arguments: dict[str, Any] = {
        "ne": np.array([3.0, 2.0, 1.0]),
        "Te": np.array([3.0, 2.0, 1.0]),
        "Ti": np.array([3.0, 2.0, 1.0]),
        "q": np.array([1.0, 2.0, 3.0]),
        "rho": np.array([0.0, 0.5, 1.0]),
        "R0": 6.2,
        "a": 2.0,
    }
    arguments.update(overrides)
    return BootstrapCurrentEstimate.from_profiles(**arguments)


def test_physical_constants_hold_their_published_values() -> None:
    """The Ejima coefficient is the ITER value and μ₀ is 4π × 10⁻⁷ H/m."""
    assert C_EJIMA == 0.4
    assert math.isclose(MU_0, 1.2566370614359173e-06, rel_tol=1e-15)


def test_budget_converts_micro_units_exactly() -> None:
    """Inductance and resistance are given in µH and µΩ and stored in H and Ω."""
    budget = FluxBudget(Phi_CS_Vs=250.0, L_plasma_uH=8.0, R_plasma_uOhm=3.0)
    assert budget.Phi_CS_Vs == 250.0
    assert budget.L_plasma_H == 8.0 * 1e-6
    assert budget.R_plasma_Ohm == 3.0 * 1e-6


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ((0.0, 1.0, 1.0), "Phi_CS_Vs must be positive"),
        ((math.inf, 1.0, 1.0), "Phi_CS_Vs must be finite"),
        ((1.0, -1.0, 1.0), "L_plasma_uH must be positive"),
        ((1.0, 1e-320, 1.0), "L_plasma_H must be positive"),
        ((1.0, 1.0, -1.0), "R_plasma_uOhm must be positive"),
        ((1.0, 1.0, 1e-320), "R_plasma_Ohm must be positive"),
    ],
)
def test_budget_refuses_each_invalid_input_with_its_own_message(
    arguments: tuple[float, float, float], message: str
) -> None:
    """Each budget input is refused by its own check, including SI underflow to zero."""
    with pytest.raises(ValueError, match=rf"^{message}$"):
        FluxBudget(*arguments)


def test_inductive_flux_is_inductance_times_current() -> None:
    """L_p · I_p with I_p converted from MA to A."""
    assert _budget().inductive_flux(15.0) == 1e-6 * 15e6
    with pytest.raises(ValueError, match=r"^Ip_MA must be nonnegative$"):
        _budget().inductive_flux(-1.0)


def test_inductive_flux_refuses_an_unrepresentable_product() -> None:
    """A finite current times a large inductance must not publish infinity."""
    budget = FluxBudget(Phi_CS_Vs=1.0, L_plasma_uH=1e10, R_plasma_uOhm=1.0)
    with pytest.raises(ValueError, match=r"^inductive flux must be finite$"):
        budget.inductive_flux(1e302)


def test_resistive_ramp_flux_integrates_resistance_current_and_time() -> None:
    """Σ R_p · I_p · dt over the trace: 2 µΩ × (1 + 2) MA × 0.5 s = 3 Vs."""
    budget = FluxBudget(Phi_CS_Vs=100.0, L_plasma_uH=1.0, R_plasma_uOhm=2.0)
    assert math.isclose(budget.resistive_flux_ramp(np.array([1.0, 2.0]), 0.5), 3.0, rel_tol=1e-12)


@pytest.mark.parametrize(
    ("trace", "dt", "message"),
    [
        (np.array([1.0, -1.0]), 0.5, "Ip_trace must be nonnegative"),
        (np.array([1.0, 2.0]), 0.0, "dt must be positive"),
        (np.array([1e302]), 1.0, "resistive ramp flux must be finite"),
    ],
)
def test_resistive_ramp_flux_refusals(trace: NDArray[np.float64], dt: float, message: str) -> None:
    """Negative current, a zero step and an overflowing integral are each refused."""
    budget = FluxBudget(Phi_CS_Vs=100.0, L_plasma_uH=1.0, R_plasma_uOhm=1e10)
    with pytest.raises(ValueError, match=rf"^{message}$"):
        budget.resistive_flux_ramp(trace, dt)


def test_ejima_startup_flux_matches_the_published_formula() -> None:
    """ΔΨ = C_Ejima · μ₀ · R₀ · I_p = 0.4 · 4π×10⁻⁷ · 6.2 m · 15 MA ≈ 46.74 Vs."""
    expected = 0.4 * (4.0 * math.pi * 1e-7) * 6.2 * 15e6
    assert math.isclose(_budget().ejima_startup_flux(6.2, 15.0), expected, rel_tol=1e-12)
    assert math.isclose(expected, 46.7468987, rel_tol=1e-8)


@pytest.mark.parametrize(
    ("R0_m", "Ip_MA", "message"),
    [
        (0.0, 1.0, "R0_m must be positive"),
        (6.2, -1.0, "Ip_MA must be nonnegative"),
        (1e308, 1e300, "Ejima startup flux must be finite"),
    ],
)
def test_ejima_startup_flux_refusals(R0_m: float, Ip_MA: float, message: str) -> None:
    """Each Ejima input and an overflowing result are refused with their own message."""
    with pytest.raises(ValueError, match=rf"^{message}$"):
        _budget().ejima_startup_flux(R0_m, Ip_MA)


def test_remaining_flux_subtracts_consumption_and_floors_at_zero() -> None:
    """100 Vs − (10 Vs inductive + 5 Vs ramp) = 85 Vs; overspending leaves exactly zero."""
    budget = _budget()
    assert budget.remaining_flux(10.0, 5.0) == 85.0
    assert budget.remaining_flux(10.0, 95.0) == 0.0
    assert budget.remaining_flux(10.0, 200.0) == 0.0


def test_remaining_flux_refusals() -> None:
    """A negative ramp flux and an overflowing consumption are refused."""
    with pytest.raises(ValueError, match=r"^ramp_flux must be nonnegative$"):
        _budget().remaining_flux(0.0, -1.0)
    large = FluxBudget(Phi_CS_Vs=1.0, L_plasma_uH=1e6, R_plasma_uOhm=1.0)
    with pytest.raises(ValueError, match=r"^consumed flux must be finite$"):
        large.remaining_flux(1e302, 1e308)


def test_flat_top_duration_divides_remaining_flux_by_resistive_loss() -> None:
    """τ = 85 Vs / (1 µΩ × (10 − 2) MA) = 10.625 s."""
    assert math.isclose(_budget().max_flattop_duration(10.0, 2.0, 5.0), 10.625, rel_tol=1e-12)


def test_fully_bootstrapped_flat_top_uses_the_one_microampere_floor() -> None:
    """With no driven current the loss uses a 1 µA floor: 85 Vs / (1 µΩ × 1 µA)."""
    duration = _budget().max_flattop_duration(10.0, 10.0, 5.0)
    assert math.isclose(duration, 85.0 / (1e-6 * 1e-6), rel_tol=1e-12)
    assert _budget().max_flattop_duration(10.0, 12.0, 5.0) == duration


@pytest.mark.parametrize(
    ("Ip_MA", "I_bs_MA", "ramp_flux", "message"),
    [
        (0.0, 0.0, 0.0, "Ip_MA must be positive"),
        (10.0, -1.0, 0.0, "I_bs_MA must be nonnegative"),
        (10.0, 0.0, -1.0, "ramp_flux must be nonnegative"),
    ],
)
def test_flat_top_duration_refusals(Ip_MA: float, I_bs_MA: float, ramp_flux: float, message: str) -> None:
    """Each flat-top input is refused by its own check."""
    with pytest.raises(ValueError, match=rf"^{message}$"):
        _budget().max_flattop_duration(Ip_MA, I_bs_MA, ramp_flux)


def test_flat_top_duration_refuses_an_underflowing_loss() -> None:
    """A loss that rounds to zero is refused rather than divided by."""
    budget = FluxBudget(Phi_CS_Vs=100.0, L_plasma_uH=1.0, R_plasma_uOhm=1e-315)
    with pytest.raises(ValueError, match=r"^resistive denominator must be positive$"):
        budget.max_flattop_duration(10.0, 10.0, 5.0)


def test_flat_top_duration_refuses_an_unrepresentable_result() -> None:
    """A tiny but nonzero loss whose quotient overflows is refused."""
    budget = FluxBudget(Phi_CS_Vs=100.0, L_plasma_uH=1.0, R_plasma_uOhm=1e-304)
    with pytest.raises(ValueError, match=r"^maximum flat-top duration must be finite$"):
        budget.max_flattop_duration(10.0, 10.0, 5.0)


def test_optimizer_keeps_its_budget_and_transport_model() -> None:
    """The planner holds the budget and the optional transport model it was given."""
    budget = _budget()

    def model(*arguments: object) -> None:
        """Stand in for a transport model."""

    optimizer = VoltSecondOptimizer(budget, model)
    assert optimizer.budget is budget
    assert optimizer.transport_model is model
    assert VoltSecondOptimizer(budget).transport_model is None


def test_linear_ramp_runs_from_zero_to_the_target() -> None:
    """The default ramp has ten samples, starts at zero and ends at the target."""
    trace = VoltSecondOptimizer(_budget()).optimize_ramp(15.0, 4.0)
    assert trace.shape == (10,)
    assert trace[0] == 0.0
    assert trace[-1] == 15.0
    np.testing.assert_allclose(trace, np.linspace(0.0, 15.0, 10), rtol=1e-12)


def test_two_sample_ramp_is_the_smallest_accepted() -> None:
    """Two samples are the minimum: the start and the target."""
    trace = VoltSecondOptimizer(_budget()).optimize_ramp(8.0, 2.0, n_segments=2)
    assert trace.tolist() == [0.0, 8.0]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ((-1.0, 4.0, 10), "Ip_target_MA must be nonnegative"),
        ((15.0, 0.0, 10), "t_ramp_max must be positive"),
        ((15.0, 4.0, 1), "n_segments must be at least 2"),
        ((15.0, 4.0, 2.5), "n_segments must be an integer"),
        ((15.0, 4.0, True), "n_segments must be an integer"),
    ],
)
def test_ramp_refusals(arguments: tuple[float, float, Any], message: str) -> None:
    """Each planner input is refused by its own check."""
    with pytest.raises(ValueError, match=rf"^{message}$"):
        VoltSecondOptimizer(_budget()).optimize_ramp(*arguments)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"ne": np.ones((3, 1))}, "ne must be a one-dimensional non-empty profile"),
        ({"ne": np.array([1.0, math.nan, 1.0])}, "ne must be finite"),
        ({"ne": np.array([1.0, 0.0, 1.0])}, "ne must be positive"),
        ({"rho": np.array([-0.1, 0.5, 1.0])}, "rho must be nonnegative"),
        ({"rho": np.array([0.5])}, "rho must contain at least two points"),
        ({"rho": np.array([0.0, 0.5, 1.5])}, r"rho must stay within the normalised interval \[0, 1\]"),
        ({"rho": np.array([0.0, 0.5, 0.5])}, "rho must be strictly increasing"),
    ],
)
def test_bootstrap_profile_refusals(overrides: dict[str, Any], message: str) -> None:
    """Profile and radial-grid refusals carry their own exact messages."""
    with pytest.raises(ValueError, match=rf"^{message}$"):
        _bootstrap(**overrides)
