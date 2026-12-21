# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Upde.

# ──────────────────────────────────────────────────────────────────────
# SCPN Control — Multi-Layer UPDE Engine (Paper 27)
# © 1996–2026 Miroslav Šotek. All rights reserved.
# Contact: www.anulum.li | protoscience@anulum.li
# ORCID: https://orcid.org/0009-0009-3560-0851
# License: GNU AGPL v3 | Commercial licensing available
# ──────────────────────────────────────────────────────────────────────
"""
Example multi-layer phase evolution parameterised by a Knm matrix.

Per-layer equation:
    dθ_{m,i}/dt = ω_{m,i}
                + K_{mm} · R_m · sin(ψ_m − θ_{m,i} − α_{mm})
                + Σ_{n≠m} K_{nm} · R_n · sin(ψ_n − θ_{m,i} − α_{nm})
                + ζ_m · sin(Ψ − θ_{m,i})

K_{mm} (diagonal):     intra-layer synchronisation
K_{nm} (off-diagonal): inter-layer bidirectional causality
ζ_m sin(Ψ − θ):       exogenous model driver

This equation is a research example, not a universal reactor law. The package
does not define how reactor diagnostics map to oscillator state, identify these
parameters from a discharge, or map model output to a physical actuator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from scpn_control._typing import FloatArray
from scpn_control.phase.knm import KnmSpec
from scpn_control.phase.kuramoto import (
    lyapunov_exponent,
    lyapunov_v,
    order_parameter,
    wrap_phase,
)

# Try to import Rust UPDE fast-path
try:
    from scpn_control_rs import upde_tick as _rust_upde_tick

    HAS_RUST_UPDE = True
except ImportError:
    HAS_RUST_UPDE = False


@dataclass
class UPDESystem:
    """Evaluate the declared example phase model driven by a ``KnmSpec``.

    The system evolves oscillator arrays only. It does not observe or actuate a
    reactor plant, and mathematical convergence does not establish reactor
    monitoring or control validity.
    """

    spec: KnmSpec
    dt: float = 1e-3
    psi_mode: str = "external"
    wrap: bool = True

    def step(
        self,
        theta_layers: Sequence[FloatArray],
        omega_layers: Sequence[FloatArray],
        *,
        psi_driver: float | None = None,
        actuation_gain: float = 1.0,
        pac_gamma: float = 0.0,
        K_override: FloatArray | None = None,
    ) -> dict[str, Any]:
        """Advance all L layers by one Euler step.

        Parameters
        ----------
        theta_layers : sequence of 1D arrays
            Phase vectors per layer.
        omega_layers : sequence of 1D arrays
            Natural frequencies per layer.
        psi_driver : float or None
            External global field phase Ψ (required if psi_mode="external").
        actuation_gain : float
            Multiplicative model gain on all coupling terms. The public name is
            retained for cross-repository compatibility; it is not a physical
            actuator command.
        pac_gamma : float
            PAC-like gating: boost inter-layer coupling by
            (1 + pac_gamma·(1 − R_source)).
        K_override : array or None
            Per-tick replacement for spec.K (adaptive coupling).

        Returns
        -------
        dict[str, Any]
            Output-state snapshot containing ``theta1``, ``dtheta``,
            ``R_layer``, ``Psi_layer``, ``R_global``, ``Psi_global``,
            ``V_layer``, and ``V_global`` for the completed Euler tick.
            The resolved global-field driver influences ``dtheta``; the
            returned ``Psi_global`` is the mean phase of ``theta1``.
        """
        K = np.asarray(K_override if K_override is not None else self.spec.K, dtype=np.float64)
        L = int(np.asarray(self.spec.K).shape[0])
        theta_arr, omega_arr = self._validate_step_inputs(
            K=K,
            theta_layers=theta_layers,
            omega_layers=omega_layers,
            actuation_gain=actuation_gain,
            pac_gamma=pac_gamma,
            K_override_provided=K_override is not None,
        )

        g = float(actuation_gain)

        # Per-layer order parameters
        Rm = np.empty(L)
        Psim = np.empty(L)
        for m in range(L):
            Rm[m], Psim[m] = order_parameter(theta_arr[m])

        # Resolve global Ψ
        if self.psi_mode == "external":
            if psi_driver is None:
                raise ValueError("psi_driver required when psi_mode='external'")
            psi_step = float(psi_driver)
        elif self.psi_mode == "global_mean_field":
            z = np.sum(Rm * np.exp(1j * Psim))
            psi_step = float(np.angle(z))
        else:
            raise ValueError(f"Unknown psi_mode: {self.psi_mode}")
        alpha = np.zeros_like(K) if self.spec.alpha is None else np.asarray(self.spec.alpha, dtype=np.float64)
        zeta = np.zeros(L) if self.spec.zeta is None else np.asarray(self.spec.zeta, dtype=np.float64)

        # Attempt Rust fast-path if all layers have same N and phases are wrapped, which the
        # kernel always does (rust absent on the CI coverage job; the numpy path below is
        # what runs there).
        if HAS_RUST_UPDE and L > 0 and self.wrap:
            n_per = len(theta_arr[0])
            if all(len(t) == n_per for t in theta_arr):
                theta_flat = np.concatenate(theta_arr).astype(np.float64)
                omega_flat = np.concatenate(omega_arr).astype(np.float64)

                res = _rust_upde_tick(
                    theta_flat,
                    omega_flat,
                    K.ravel() * g,
                    alpha.ravel(),
                    zeta,
                    L,
                    n_per,
                    self.dt,
                    psi_step,
                    float(pac_gamma),
                )

                required_rust_fields = (
                    "theta_flat",
                    "dtheta_flat",
                    "r_layer",
                    "psi_layer",
                    "r_global",
                    "psi_global",
                    "v_layer",
                    "v_global",
                )
                if all(hasattr(res, field_name) for field_name in required_rust_fields):
                    # Reshape theta1 and dtheta back to layers.
                    theta1_flat = np.asarray(res.theta_flat, dtype=np.float64)
                    dtheta_flat = np.asarray(res.dtheta_flat, dtype=np.float64)
                    r_layer = np.asarray(res.r_layer, dtype=np.float64)
                    psi_layer = np.asarray(res.psi_layer, dtype=np.float64)
                    v_layer = np.asarray(res.v_layer, dtype=np.float64)
                    rust_arrays = (theta1_flat, dtheta_flat, r_layer, psi_layer, v_layer)
                    rust_scalars = (float(res.r_global), float(res.psi_global), float(res.v_global))
                    if (
                        theta1_flat.shape == (L * n_per,)
                        and dtheta_flat.shape == (L * n_per,)
                        and r_layer.shape == (L,)
                        and psi_layer.shape == (L,)
                        and v_layer.shape == (L,)
                        and all(np.isfinite(array).all() for array in rust_arrays)
                        and all(np.isfinite(value) for value in rust_scalars)
                    ):
                        theta1_rust = [theta1_flat[m * n_per : (m + 1) * n_per] for m in range(L)]
                        dtheta_rust = [dtheta_flat[m * n_per : (m + 1) * n_per] for m in range(L)]

                        return {
                            "theta1": theta1_rust,
                            "dtheta": dtheta_rust,
                            "R_layer": r_layer,
                            "Psi_layer": psi_layer,
                            "R_global": rust_scalars[0],
                            "Psi_global": rust_scalars[1],
                            "V_layer": v_layer,
                            "V_global": rust_scalars[2],
                        }

        # Python fallback (supports non-uniform N)
        theta1: list[FloatArray] = []
        dtheta_all: list[FloatArray] = []

        for m in range(L):
            th = theta_arr[m]
            om = omega_arr[m]

            # Intra-layer: K_{mm} R_m sin(ψ_m − θ − α_{mm})
            dth = om + g * K[m, m] * Rm[m] * np.sin(Psim[m] - th - alpha[m, m])

            # Inter-layer: Σ_{n≠m} K_{nm} R_n sin(ψ_n − θ − α_{nm})
            for n in range(L):
                if n == m:
                    continue
                pac_gate = 1.0 + pac_gamma * (1.0 - Rm[n])
                dth += g * pac_gate * K[n, m] * Rm[n] * np.sin(Psim[n] - th - alpha[n, m])

            # Global driver: ζ_m sin(Ψ − θ)
            if zeta[m] != 0.0:
                dth += zeta[m] * np.sin(psi_step - th)

            th_next = th + self.dt * dth
            if self.wrap:
                th_next = wrap_phase(th_next)

            theta1.append(th_next)
            dtheta_all.append(dth)

        theta1_flat = np.concatenate([np.asarray(t).ravel() for t in theta1])
        R_global, Psi_global = order_parameter(theta1_flat)
        R_layer_out = np.empty(L)
        Psi_layer_out = np.empty(L)
        for m in range(L):
            R_layer_out[m], Psi_layer_out[m] = order_parameter(theta1[m])

        # Per-layer Lyapunov V_m(t) = (1/N_m) Σ (1 − cos(θ_{m,i} − Ψ)).
        V_layer = np.array([lyapunov_v(theta1[m], Psi_global) for m in range(L)])
        V_global = lyapunov_v(theta1_flat, Psi_global)

        return {
            "theta1": theta1,
            "dtheta": dtheta_all,
            "R_layer": R_layer_out,
            "Psi_layer": Psi_layer_out,
            "R_global": R_global,
            "Psi_global": Psi_global,
            "V_layer": V_layer,
            "V_global": V_global,
        }

    def _validate_step_inputs(
        self,
        *,
        K: FloatArray,
        theta_layers: Sequence[FloatArray],
        omega_layers: Sequence[FloatArray],
        actuation_gain: float,
        pac_gamma: float,
        K_override_provided: bool,
    ) -> tuple[list[FloatArray], list[FloatArray]]:
        """Validate one UPDE tick before computing order parameters."""
        if not np.isfinite(self.dt) or self.dt <= 0.0:
            raise ValueError("dt must be positive and finite")
        if not np.isfinite(actuation_gain):
            raise ValueError("actuation_gain must be finite")
        if not np.isfinite(pac_gamma):
            raise ValueError("pac_gamma must be finite")

        expected_shape = np.asarray(self.spec.K).shape
        if K.shape != expected_shape:
            name = "K_override" if K_override_provided else "K"
            raise ValueError(f"{name} shape {K.shape} != {expected_shape}")
        if not np.isfinite(K).all():
            name = "K_override" if K_override_provided else "K"
            raise ValueError(f"{name} must contain only finite values")
        if np.any(K < 0.0):
            name = "K_override" if K_override_provided else "K"
            raise ValueError(f"{name} must be non-negative")

        L = expected_shape[0]
        if len(theta_layers) != L or len(omega_layers) != L:
            raise ValueError(
                f"Expected {L} layers, got theta_layers={len(theta_layers)}, omega_layers={len(omega_layers)}"
            )

        theta_arr: list[FloatArray] = []
        omega_arr: list[FloatArray] = []
        for m, (theta, omega) in enumerate(zip(theta_layers, omega_layers, strict=True)):
            th = np.asarray(theta, dtype=np.float64)
            om = np.asarray(omega, dtype=np.float64)
            if th.ndim != 1:
                raise ValueError(f"theta_layers[{m}] must be a 1D phase vector")
            if om.ndim != 1:
                raise ValueError(f"omega_layers[{m}] must be a 1D frequency vector")
            if th.shape != om.shape:
                raise ValueError(f"omega_layers[{m}] shape {om.shape} != theta_layers[{m}] shape {th.shape}")
            if not np.isfinite(th).all():
                raise ValueError(f"theta_layers[{m}] must contain only finite values")
            if not np.isfinite(om).all():
                raise ValueError(f"omega_layers[{m}] must contain only finite values")
            theta_arr.append(th)
            omega_arr.append(om)

        return theta_arr, omega_arr

    def run(
        self,
        n_steps: int,
        theta_layers: Sequence[FloatArray],
        omega_layers: Sequence[FloatArray],
        *,
        psi_driver: float | None = None,
        actuation_gain: float = 1.0,
        pac_gamma: float = 0.0,
        K_override: FloatArray | None = None,
    ) -> dict[str, Any]:
        """Run n_steps and return trajectory of per-layer R and global R."""
        R_layer_hist = []
        R_global_hist = []
        current = [np.asarray(t, dtype=np.float64).copy() for t in theta_layers]

        for _ in range(n_steps):
            out = self.step(
                current,
                omega_layers,
                psi_driver=psi_driver,
                actuation_gain=actuation_gain,
                pac_gamma=pac_gamma,
                K_override=K_override,
            )
            current = out["theta1"]
            R_layer_hist.append(out["R_layer"].copy())
            R_global_hist.append(out["R_global"])

        return {
            "theta_final": current,
            "R_layer_hist": np.array(R_layer_hist),
            "R_global_hist": np.array(R_global_hist),
        }

    def run_lyapunov(
        self,
        n_steps: int,
        theta_layers: Sequence[FloatArray],
        omega_layers: Sequence[FloatArray],
        *,
        psi_driver: float | None = None,
        actuation_gain: float = 1.0,
        pac_gamma: float = 0.0,
        K_override: FloatArray | None = None,
    ) -> dict[str, Any]:
        """Run n_steps with Lyapunov tracking.

        Returns R histories, V histories, and per-layer + global λ.
        λ < 0 ⟹ stable convergence toward Ψ.
        """
        R_layer_hist = []
        R_global_hist = []
        V_layer_hist = []
        V_global_hist = []
        current = [np.asarray(t, dtype=np.float64).copy() for t in theta_layers]

        for _ in range(n_steps):
            out = self.step(
                current,
                omega_layers,
                psi_driver=psi_driver,
                actuation_gain=actuation_gain,
                pac_gamma=pac_gamma,
                K_override=K_override,
            )
            current = out["theta1"]
            R_layer_hist.append(out["R_layer"].copy())
            R_global_hist.append(out["R_global"])
            V_layer_hist.append(out["V_layer"].copy())
            V_global_hist.append(out["V_global"])

        V_layer_arr = np.array(V_layer_hist)  # (n_steps, L)
        V_global_arr = np.array(V_global_hist)  # (n_steps,)

        L = V_layer_arr.shape[1]
        lambda_layer = np.array([lyapunov_exponent(V_layer_arr[:, m].tolist(), self.dt) for m in range(L)])
        lambda_global = lyapunov_exponent(V_global_arr.tolist(), self.dt)

        return {
            "theta_final": current,
            "R_layer_hist": np.array(R_layer_hist),
            "R_global_hist": np.array(R_global_hist),
            "V_layer_hist": V_layer_arr,
            "V_global_hist": V_global_arr,
            "lambda_layer": lambda_layer,
            "lambda_global": lambda_global,
        }
