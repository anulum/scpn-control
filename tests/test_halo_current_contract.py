# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Halo current model contract tests
"""Circuit parameters, traces, defaults and refusals of the halo current model.

An independent transcription of the documented L/R circuit is the oracle:

- halo resistance ``R_h = η · 2π R₀ / (d · a · max(f, 0.01))``;
- halo and plasma inductances ``μ₀ R₀ (ln(8R₀/a) − 2 + l_i/2)`` with ``l_i = 1``;
- mutual inductance ``M = f · √(L_p L_h)``;
- an explicit Euler step of the exponential quench and of
  ``L_h dI_h/dt + R_h I_h = M |dI_p/dt|``, with both currents floored at zero.

The model must reproduce the oracle on the ITER default case and on cases that
reach the floors: a stiff wall, a quench faster than the step, a vanishing
resistance and a vanishing inductance.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from scpn_control.control._halo_current_model import HaloCurrentModel


@dataclass(frozen=True)
class _Case:
    """One model configuration and simulation setting."""

    plasma_current_ma: float = 15.0
    minor_radius_m: float = 2.0
    major_radius_m: float = 6.2
    wall_resistivity_ohm_m: float = 7e-7
    wall_thickness_m: float = 0.06
    tpf: float = 2.0
    contact_fraction: float = 0.3
    tau_cq_s: float = 0.01
    duration_s: float = 0.05
    dt_s: float = 1e-5


_CASES = {
    "iter-default": _Case(),
    "stiff-wall": _Case(wall_resistivity_ohm_m=1.0, duration_s=2e-4),
    "quench-faster-than-step": _Case(tau_cq_s=1e-6, duration_s=1e-4),
    "vanishing-resistance": _Case(wall_resistivity_ohm_m=1e-20, duration_s=1e-4),
    "vanishing-inductance": _Case(minor_radius_m=1e-10, major_radius_m=1e-9, duration_s=1e-4),
    "uneven-final-step": _Case(duration_s=1.05e-4, dt_s=2e-5, contact_fraction=1.0),
}


def _model(case: _Case) -> HaloCurrentModel:
    """Build the model under test for a case."""
    return HaloCurrentModel(
        plasma_current_ma=case.plasma_current_ma,
        minor_radius_m=case.minor_radius_m,
        major_radius_m=case.major_radius_m,
        wall_resistivity_ohm_m=case.wall_resistivity_ohm_m,
        wall_thickness_m=case.wall_thickness_m,
        tpf=case.tpf,
        contact_fraction=case.contact_fraction,
    )


def _oracle(case: _Case) -> dict[str, Any]:
    """Evaluate the documented circuit and its Euler integration for a case."""
    mu0 = 4.0e-7 * math.pi
    ip0 = case.plasma_current_ma * 1e6
    a, r0 = case.minor_radius_m, case.major_radius_m
    r_h = (
        case.wall_resistivity_ohm_m
        * 2.0
        * math.pi
        * r0
        / (case.wall_thickness_m * a * max(case.contact_fraction, 0.01))
    )
    l_h = mu0 * r0 * (math.log(8.0 * r0 / a) - 2.0 + 1.0 / 2.0)
    l_p = mu0 * r0 * (math.log(8.0 * r0 / a) - 2.0 + 1.0 / 2.0)
    m = case.contact_fraction * math.sqrt(l_p * l_h)
    ip, ih = ip0, 0.0
    times, halo, plasma, ratios = [], [], [], []
    for step in range(math.ceil(case.duration_s / case.dt_s)):
        t = step * case.dt_s
        step_dt = min(case.dt_s, case.duration_s - t)
        times.append(1000.0 * t)
        dip_dt = -ip / case.tau_cq_s
        ip = max(ip + dip_dt * step_dt, 0.0)
        dih_dt = (m * abs(dip_dt) - r_h * ih) / max(l_h, 1e-12)
        ih = max(ih + dih_dt * step_dt, 0.0)
        halo.append(ih / 1e6)
        plasma.append(ip / 1e6)
        ratios.append(case.tpf * ih / ip0)
    peak = max(halo)
    return {
        "R_h": r_h,
        "L_h": l_h,
        "M": m,
        "tau_h": l_h / max(r_h, 1e-12),
        "time_ms": times,
        "halo_current_ma": halo,
        "plasma_current_ma": plasma,
        "tpf_x_ihalo_over_ip": ratios,
        "peak_halo_ma": peak,
        "peak_tpf_product": max(ratios),
        "wall_force_mn_m": mu0 * (peak * 1e6) * ip0 / (2.0 * math.pi * a) / 1e6,
    }


@pytest.mark.parametrize("name", sorted(_CASES))
def test_model_reproduces_the_documented_circuit(name: str) -> None:
    """Circuit parameters and every trace equal the oracle to twelve digits."""
    case = _CASES[name]
    expected = _oracle(case)
    model = _model(case)
    for attribute in ("R_h", "L_h", "M", "tau_h"):
        assert math.isclose(getattr(model, attribute), expected[attribute], rel_tol=1e-12), attribute
    result = model.simulate(tau_cq_s=case.tau_cq_s, duration_s=case.duration_s, dt_s=case.dt_s)
    for field in ("time_ms", "halo_current_ma", "plasma_current_ma", "tpf_x_ihalo_over_ip"):
        np.testing.assert_allclose(getattr(result, field), expected[field], rtol=1e-12, atol=0.0, err_msg=field)
    for field in ("peak_halo_ma", "peak_tpf_product", "wall_force_mn_m"):
        assert math.isclose(getattr(result, field), expected[field], rel_tol=1e-12), field


def test_iter_default_circuit_values_by_hand() -> None:
    """R_h = 7e-7 · 2π · 6.2 / (0.06 · 2 · 0.3) ≈ 7.5747e-4 Ω and L_h = μ₀ · 6.2 · (ln 24.8 − 1.5)."""
    model = HaloCurrentModel()
    assert math.isclose(model.R_h, 7.574729e-4, rel_tol=1e-6)
    assert math.isclose(model.L_h, 1.2566370614359173e-06 * 6.2 * (math.log(24.8) - 1.5), rel_tol=1e-12)
    assert math.isclose(model.M, 0.3 * model.L_h, rel_tol=1e-12)


def test_defaults_are_the_iter_like_reference_case() -> None:
    """The constructor and simulation defaults are the ITER-like values in the documentation."""
    model = HaloCurrentModel()
    assert (model.Ip0, model.a, model.R0) == (15.0e6, 2.0, 6.2)
    assert (model.eta_wall, model.d_wall, model.tpf, model.f_contact) == (7e-7, 0.06, 2.0, 0.3)
    default = model.simulate()
    explicit = model.simulate(tau_cq_s=0.01, duration_s=0.05, dt_s=1e-5)
    assert len(default.time_ms) == 5000
    assert default.halo_current_ma == explicit.halo_current_ma


def test_full_contact_and_a_single_full_step_are_accepted() -> None:
    """A contact fraction of 1 and a step equal to the duration are inside the domain."""
    model = HaloCurrentModel(contact_fraction=1.0)
    assert model.f_contact == 1.0
    result = model.simulate(duration_s=0.01, dt_s=0.01)
    assert result.time_ms == [0.0]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"plasma_current_ma": 0.0}, "plasma_current_ma must be > 0."),
        ({"minor_radius_m": -1.0}, "minor_radius_m must be > 0."),
        ({"major_radius_m": 0.0}, "major_radius_m must be > 0."),
        ({"wall_resistivity_ohm_m": 0.0}, "wall_resistivity_ohm_m must be > 0."),
        ({"wall_thickness_m": 0.0}, "wall_thickness_m must be > 0."),
        ({"tpf": 0.0}, "tpf must be > 0."),
        ({"minor_radius_m": 6.2}, "minor_radius_m must be smaller than major_radius_m"),
        ({"contact_fraction": math.nan}, "contact_fraction must be finite."),
        ({"contact_fraction": 0.0}, "contact_fraction must be in (0, 1], got 0.0"),
        ({"contact_fraction": 1.5}, "contact_fraction must be in (0, 1], got 1.5"),
    ],
)
def test_construction_refusals(overrides: dict[str, float], message: str) -> None:
    """Each constructor input is refused with its exact message."""
    with pytest.raises(ValueError, match=rf"^{re.escape(message)}$"):
        HaloCurrentModel(**overrides)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ((0.0, 0.05, 1e-5), "tau_cq_s must be > 0."),
        ((0.01, 0.0, 1e-5), "duration_s must be > 0."),
        ((0.01, 0.05, 0.0), "dt_s must be > 0."),
        ((0.01, 0.01, 0.02), "dt_s (0.02) must be <= duration_s (0.01)"),
    ],
)
def test_simulation_refusals(arguments: tuple[float, float, float], message: str) -> None:
    """Each simulation input is refused with its exact message."""
    with pytest.raises(ValueError, match=rf"^{re.escape(message)}$"):
        HaloCurrentModel().simulate(*arguments)
