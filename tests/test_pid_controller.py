# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Anti-Windup PID Controller Tests
"""Unit coverage for the anti-windup PID law and its flight-sim wiring.

Mirrors the Rust ``control_control::pid`` test suite: legacy-identity, saturation,
directional anti-windup (freeze under sustained saturation, still integrate away
from the limit), slew limiting, envelope validation, and reset semantics.
"""

from __future__ import annotations

import math

import pytest

from scpn_control.control.pid_controller import PIDController
from scpn_control.control.tokamak_flight_sim import IsoFluxController


class _DummyKernel:
    """Minimal kernel stand-in exposing an empty coil configuration."""

    def __init__(self, config_file: str) -> None:
        """Ignore the configuration path and expose no coils."""
        self.cfg: dict[str, object] = {"coils": []}


def test_unconfigured_envelope_is_bit_identical_to_ideal_law() -> None:
    """With no envelope the output equals ``kp*e + ki*Σe + kd*Δe`` exactly."""
    pid = PIDController(kp=2.0, ki=0.1, kd=0.5)
    err_sum = 0.0
    last_err = 0.0
    for error in (1.0, -0.5, 3.0, -2.0, 0.25):
        err_sum += error
        d_err = error - last_err
        last_err = error
        expected = 2.0 * error + 0.1 * err_sum + 0.5 * d_err
        assert pid.step(error) == expected


def test_output_saturation_clamps_symmetrically() -> None:
    """Large errors of either sign are clamped to the matching output limit."""
    pid = PIDController(kp=10.0, ki=0.0, kd=0.0).with_output_limits(-5.0, 5.0)
    assert pid.step(100.0) == 5.0
    assert pid.step(-100.0) == -5.0


def test_anti_windup_freezes_integrator_under_sustained_saturation() -> None:
    """A saturated controller recovers at once; an unguarded one stays wound up."""
    limit = 5.0
    guarded = PIDController(kp=1.0, ki=0.5, kd=0.0).with_output_limits(-limit, limit)
    naive = PIDController(kp=1.0, ki=0.5, kd=0.0)
    for _ in range(200):
        applied = guarded.step(10.0)
        assert applied <= limit + 1e-12
        naive.step(10.0)
    # Error reverses: the guarded controller responds immediately; the naive one
    # is still discharging a huge wound-up integral.
    guarded_recovery = guarded.step(-1.0)
    naive_recovery = naive.step(-1.0)
    assert guarded_recovery < 0.0
    assert naive_recovery > 100.0


def test_anti_windup_still_integrates_away_from_the_limit() -> None:
    """An error that drives the output off the limit is still integrated."""
    pid = PIDController(kp=1.0, ki=1.0, kd=0.0).with_output_limits(-5.0, 5.0)
    for _ in range(20):
        pid.step(10.0)
    first = pid.step(-1.0)
    second = pid.step(-1.0)
    assert first < 5.0
    assert second < first


def test_slew_limit_bounds_per_step_change() -> None:
    """Each step changes the output by at most the slew limit."""
    pid = PIDController(kp=100.0, ki=0.0, kd=0.0).with_slew_limit(2.0)
    assert pid.step(1.0) == 2.0
    assert pid.step(1.0) == 4.0


def test_reset_clears_slew_and_integral_state() -> None:
    """A reset restarts the slew ramp from zero output."""
    pid = PIDController(kp=100.0, ki=0.0, kd=0.0).with_slew_limit(2.0)
    pid.step(1.0)
    pid.reset()
    assert pid.step(1.0) == 2.0


def test_reset_clears_integral_and_derivative_memory() -> None:
    """After a reset a zero error yields exactly zero, so no stale sum or error remains."""
    pid = PIDController(kp=1.0, ki=1.0, kd=1.0)
    for error in (2.0, -0.5, 1.5):
        pid.step(error)
    pid.reset()
    assert pid.step(0.0) == 0.0
    assert PIDController(kp=0.0, ki=1.0, kd=0.0).step(0.0) == 0.0
    integral_only = PIDController(kp=0.0, ki=1.0, kd=0.0)
    integral_only.step(3.0)
    integral_only.reset()
    assert integral_only.step(0.0) == 0.0
    derivative_only = PIDController(kp=0.0, ki=0.0, kd=1.0)
    derivative_only.step(3.0)
    derivative_only.reset()
    assert derivative_only.step(0.0) == 0.0


def test_equal_output_limits_pin_the_output() -> None:
    """Equal bounds are ordered, so they are accepted and fix the output."""
    pid = PIDController(kp=1.0, ki=0.0, kd=0.0).with_output_limits(0.5, 0.5)
    assert pid.step(3.0) == 0.5
    assert pid.step(-3.0) == 0.5


def test_slew_limit_below_one_is_accepted_and_enforced() -> None:
    """Any strictly positive slew limit is valid, fractional ones included."""
    pid = PIDController(kp=1.0, ki=0.0, kd=0.0).with_slew_limit(0.5)
    assert pid.step(3.0) == 0.5
    assert pid.step(3.0) == 1.0


def test_slew_limit_measures_change_from_the_last_output() -> None:
    """Holding the output steady is a zero change, never a clamped one."""
    pid = PIDController(kp=1.0, ki=0.0, kd=0.0).with_slew_limit(1.0)
    assert pid.step(0.8) == 0.8
    assert pid.step(0.8) == 0.8
    assert pid.step(0.1) == 0.1


def test_change_equal_to_the_slew_limit_passes_unmodified() -> None:
    """A step whose change equals the limit returns the saturated value bit for bit.

    From 1.1 to 0.1 the change is exactly -1.0. Rebuilding the output as
    ``last + copysign(slew_max, delta)`` would round to 0.10000000000000009.
    """
    pid = PIDController(kp=1.0, ki=0.0, kd=0.0).with_slew_limit(2.0)
    assert pid.step(1.1) == 1.1
    pid.with_slew_limit(1.0)
    assert pid.step(0.1) == 0.1


def test_anti_windup_freezes_on_a_small_same_direction_clamp() -> None:
    """A clamp of 0.2 against an error of 0.6 still freezes the integral."""
    pid = PIDController(kp=1.0, ki=1.0, kd=0.0).with_output_limits(-1.0, 1.0)
    assert pid.step(0.6) == 1.0
    assert pid.step(0.0) == 0.0


def test_rejects_non_finite_gains() -> None:
    """A NaN gain is refused with the exact gain message."""
    with pytest.raises(ValueError, match=r"^pid gains must be finite$"):
        PIDController(kp=math.nan, ki=0.1, kd=0.2)


def test_rejects_non_finite_error() -> None:
    """An infinite error is refused with the exact input message."""
    pid = PIDController(kp=1.0, ki=0.1, kd=0.2)
    with pytest.raises(ValueError, match=r"^pid error input must be finite$"):
        pid.step(math.inf)


@pytest.mark.parametrize("bounded", [False, True])
def test_finite_inputs_cannot_overflow_pid_state(bounded: bool) -> None:
    """A derivative overflow must refuse before changing controller state."""
    pid = PIDController(kp=0.0, ki=0.0, kd=0.0)
    if bounded:
        pid.with_output_limits(-1.0, 1.0)
    pid.step(-1e308)
    before = vars(pid).copy()
    with pytest.raises(ValueError, match=r"^pid arithmetic must remain finite$"):
        pid.step(1e308)
    assert vars(pid) == before
    assert pid.step(0.0) == 0.0


def test_finite_gain_product_overflow_is_atomic() -> None:
    """A finite gain and input must not publish infinite output."""
    pid = PIDController(kp=1e308, ki=0.0, kd=0.0)
    before = vars(pid).copy()
    with pytest.raises(ValueError, match=r"^pid arithmetic must remain finite$"):
        pid.step(2.0)
    assert vars(pid) == before
    assert pid.step(0.0) == 0.0


def test_finite_integral_sum_overflow_is_atomic() -> None:
    """An overflowing accumulator must leave the prior step recoverable."""
    pid = PIDController(kp=0.0, ki=0.0, kd=0.0)
    pid.step(1e308)
    before = vars(pid).copy()
    with pytest.raises(ValueError, match=r"^pid arithmetic must remain finite$"):
        pid.step(1e308)
    assert vars(pid) == before
    assert pid.step(0.0) == 0.0


def test_output_limit_validation() -> None:
    """Non-finite or reversed output limits are refused with their exact messages."""
    with pytest.raises(ValueError, match=r"^pid output limits must be finite$"):
        PIDController(kp=1.0, ki=0.0, kd=0.0).with_output_limits(math.nan, 1.0)
    with pytest.raises(ValueError, match=r"^pid output_min must not exceed output_max$"):
        PIDController(kp=1.0, ki=0.0, kd=0.0).with_output_limits(1.0, -1.0)


def test_slew_limit_validation() -> None:
    """A zero or infinite slew limit is refused with the exact slew message."""
    with pytest.raises(ValueError, match=r"^pid slew_max must be finite and > 0$"):
        PIDController(kp=1.0, ki=0.0, kd=0.0).with_slew_limit(0.0)
    with pytest.raises(ValueError, match=r"^pid slew_max must be finite and > 0$"):
        PIDController(kp=1.0, ki=0.0, kd=0.0).with_slew_limit(math.inf)


def test_flight_sim_wires_anti_windup_envelope_into_both_pids() -> None:
    """The flight simulator gives both position PIDs the clamped anti-windup envelope."""
    limit = 3.0
    sim = IsoFluxController(
        config_file="dummy.json",
        kernel_factory=_DummyKernel,
        verbose=False,
        actuator_current_delta_limit=limit,
    )
    assert isinstance(sim.pid_R, PIDController)
    assert isinstance(sim.pid_Z, PIDController)
    # A sustained saturating position error must not wind either integrator up:
    # the output stays clamped and recovery on error reversal is immediate.
    for _ in range(200):
        assert abs(sim.pid_R.step(100.0)) <= limit + 1e-12
    assert sim.pid_R.step(-1.0) < 0.0
