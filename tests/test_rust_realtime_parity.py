# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Test Rust Realtime Parity.
"""Verify Rust PyRealtimeMonitor tick matches Python RealtimeMonitor."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, cast

import numpy as np
import pytest
from numpy.typing import NDArray

if TYPE_CHECKING:
    from scpn_control.phase.realtime_monitor import RealtimeMonitor


class _RustMonitor(Protocol):
    """The part of the native monitor these tests call."""

    @property
    def tick_count(self) -> int:
        """Return the number of native monitor ticks since construction/reset."""

    def tick(self) -> dict[str, object]:
        """Advance the native monitor and return the public snapshot mapping."""

    def reset(self, theta_flat: NDArray[np.float64]) -> None:
        """Reset native monitor state from a contiguous flattened phase vector."""


class _RustBindings(Protocol):
    """The native module as these tests use it."""

    def PyRealtimeMonitor(
        self,
        knm_flat: NDArray[np.float64],
        zeta_flat: NDArray[np.float64],
        theta_flat: NDArray[np.float64],
        omega_flat: NDArray[np.float64],
        n_layers: int,
        n_per: int,
        *,
        dt: float,
        psi_driver: float,
    ) -> _RustMonitor:
        """Construct the native real-time monitor binding."""


try:
    import scpn_control_rs as _scpn_control_rs

    HAS_RUST = True
except ImportError:
    _scpn_control_rs = None
    HAS_RUST = False

pytestmark = pytest.mark.skipif(not HAS_RUST, reason="Rust bindings not compiled")

SharedState = tuple["RealtimeMonitor", _RustMonitor, int, int]


def _as_float(value: object) -> float:
    """Return a Python float from a scalar snapshot value."""
    if isinstance(value, int | float | np.floating):
        return float(value)
    raise AssertionError(f"expected numeric scalar, got {type(value).__name__}")


@pytest.fixture
def shared_state() -> SharedState:
    """Build matching Python and Rust monitors from identical initial state."""
    from scpn_control.phase.knm import build_knm_paper27
    from scpn_control.phase.realtime_monitor import RealtimeMonitor

    rust_bindings = cast(_RustBindings, _scpn_control_rs)

    L, N_per = 4, 20
    seed = 42
    dt = 1e-3
    zeta_val = 0.5
    psi = 0.3

    spec = build_knm_paper27(L=L, zeta_uniform=zeta_val)
    # Python monitor
    py_mon = RealtimeMonitor.from_paper27(
        L=L,
        N_per=N_per,
        dt=dt,
        zeta_uniform=zeta_val,
        psi_driver=psi,
        seed=seed,
    )

    # Rust monitor — needs flat arrays
    knm_flat = spec.K.ravel().astype(np.float64)
    zeta_flat = np.full(L, zeta_val, dtype=np.float64)
    theta_flat = np.concatenate([t.ravel() for t in py_mon.theta_layers]).astype(np.float64)
    omega_flat = np.concatenate([o.ravel() for o in py_mon.omega_layers]).astype(np.float64)

    rs_mon = rust_bindings.PyRealtimeMonitor(
        knm_flat,
        zeta_flat,
        theta_flat,
        omega_flat,
        L,
        N_per,
        dt=dt,
        psi_driver=psi,
    )

    return py_mon, rs_mon, L, N_per


def test_single_tick_parity(shared_state: SharedState) -> None:
    """One tick gives the same order parameters and the full snapshot."""
    py_mon, rs_mon, L, N_per = shared_state

    py_snap = py_mon.tick()
    rs_snap = rs_mon.tick()

    assert rs_snap["tick"] == 1
    assert set(rs_snap) >= {
        "dtheta_flat",
        "Psi_layer",
        "R_global",
        "Psi_global",
        "V_layer",
        "V_global",
    }
    assert np.asarray(rs_snap["dtheta_flat"]).shape == (L * N_per,)
    assert np.asarray(rs_snap["Psi_layer"]).shape == (L,)
    np.testing.assert_allclose(_as_float(rs_snap["R_global"]), _as_float(py_snap["R_global"]), atol=0.05)
    np.testing.assert_allclose(_as_float(rs_snap["Psi_global"]), _as_float(py_snap["Psi_global"]), atol=0.05)
    np.testing.assert_allclose(
        np.array(rs_snap["R_layer"], dtype=np.float64),
        np.array(py_snap["R_layer"], dtype=np.float64),
        atol=0.05,
    )


def test_multi_tick_convergence(shared_state: SharedState) -> None:
    """Both monitors stay finite and coherent over 200 ticks."""
    py_mon, rs_mon, _layers, _n_per = shared_state

    py_snap: dict[str, object] = {}
    rs_snap: dict[str, object] = {}
    for _ in range(200):
        py_snap = py_mon.tick()
        rs_snap = rs_mon.tick()

    # Both should converge — R_global should be positive
    assert _as_float(py_snap["R_global"]) > 0.1
    assert _as_float(rs_snap["R_global"]) > 0.1
    # V_global should be finite
    assert np.isfinite(_as_float(rs_snap["V_global"]))


def test_monitor_and_numpy_step_agree_on_a_directed_matrix() -> None:
    """The native monitor reads row as source and column as target, like ``KnmSpec``.

    One more, uncoupled layer of another size keeps the Python system on its
    NumPy path, because the native step needs equal layer sizes.
    """
    from scpn_control.phase.knm import KnmSpec
    from scpn_control.phase.upde import UPDESystem

    rng = np.random.default_rng(20261222)
    layers, size, dt, psi = 4, 5, 1e-2, 0.3
    coupling = rng.uniform(0.1, 1.0, (layers, layers))
    zeta = rng.uniform(0.1, 0.5, layers)
    theta = rng.uniform(-np.pi, np.pi, (layers, size))
    omega = rng.normal(size=(layers, size))
    monitor = cast(_RustBindings, _scpn_control_rs).PyRealtimeMonitor(
        coupling.ravel(), zeta, theta.ravel(), omega.ravel(), layers, size, dt=dt, psi_driver=psi
    )
    system = UPDESystem(spec=KnmSpec(K=np.pad(coupling, (0, 1)), zeta=np.pad(zeta, (0, 1))), dt=dt)
    phases = [*theta, np.zeros(2)]
    for _ in range(20):
        phases = system.step(phases, [*omega, np.zeros(2)], psi_driver=psi)["theta1"]
        native = np.asarray(monitor.tick()["theta_flat"], dtype=np.float64)
        np.testing.assert_allclose(native, np.concatenate(phases[:layers]), rtol=0.0, atol=1e-12)


def test_rust_monitor_reset(shared_state: SharedState) -> None:
    """A reset takes the new phases and restarts the tick count."""
    _, rs_mon, L, N_per = shared_state

    rs_mon.tick()
    rs_mon.tick()
    assert rs_mon.tick_count == 2

    rng = np.random.default_rng(99)
    new_theta = rng.uniform(-np.pi, np.pi, L * N_per).astype(np.float64)
    rs_mon.reset(new_theta)
    assert rs_mon.tick_count == 0
