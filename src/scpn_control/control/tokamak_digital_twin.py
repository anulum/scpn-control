# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Tokamak Digital Twin.

# ──────────────────────────────────────────────────────────────────────
# SCPN Control — Tokamak Digital Twin
# © 1996–2026 Miroslav Šotek. All rights reserved.
# Contact: www.anulum.li | protoscience@anulum.li
# ORCID: https://orcid.org/0009-0009-3560-0851
# License: GNU AGPL v3 | Commercial licensing available
# ──────────────────────────────────────────────────────────────────────
"""Digital-twin runtime for reduced tokamak state evolution and actuator coupling."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from scpn_control._typing import AnyFloatArray, BoolArray, FloatArray

try:
    import matplotlib.pyplot as plt

    HAS_MPL = True
except ImportError:
    HAS_MPL = False

try:
    from scpn_control.io.imas_connector import (
        digital_twin_history_to_ids,
        digital_twin_history_to_ids_pulse,
        digital_twin_summary_to_ids,
    )

    HAS_IMAS = True
except ImportError:
    HAS_IMAS = False

import logging

logger = logging.getLogger(__name__)

# --- HYPER-PARAMETERS ---
GRID_SIZE = 40  # 40x40 Poloidal Cross-section
TIME_STEPS = 10000  # Training duration (Increased)
LEARNING_RATE = 0.0001  # Reduced for stability
HIDDEN_SIZE = 64
BATCH_SIZE = 32
MEMORY_SIZE = 1000

# Physics Constants
R_MAJ = 2.0  # Major Radius
R_MIN = 0.8  # Minor Radius


def _resolve_rng(seed: int, rng: np.random.Generator | None) -> np.random.Generator:
    """Return ``rng`` when it is a NumPy generator, or a new generator from ``seed``."""
    if rng is not None:
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator when provided")
        return rng
    return np.random.default_rng(int(seed))


def _require_non_negative_finite(name: str, value: float) -> float:
    """Return ``value`` as a float; refuse a non-finite or negative one by name."""
    scalar = float(value)
    if not np.isfinite(scalar) or scalar < 0.0:
        raise ValueError(f"{name} must be finite and >= 0.")
    return scalar


def _require_finite(name: str, value: float) -> float:
    """Return ``value`` as a float; refuse a non-finite one by name."""
    scalar = float(value)
    if not np.isfinite(scalar):
        raise ValueError(f"{name} must be finite.")
    return scalar


def _require_positive_float(name: str, value: float) -> float:
    """Return ``value`` as a float; refuse a non-finite, zero or negative one by name."""
    scalar = float(value)
    if not np.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be finite and > 0.")
    return scalar


class TokamakTopology:
    """
    Handles the magnetic geometry (Safety Factor q-profile).

    Instabilities occur at 'Rational Surfaces' (q = 2, q = 3, q = 1.5).
    """

    def __init__(self, size: int = GRID_SIZE) -> None:
        """Create the normalised radius map, the plasma mask and the initial q-profile."""
        self.size = size
        # Create coordinate grid (centered)
        half = size // 2
        y, x = np.ogrid[-half:half, -half:half]
        self.r_map = np.sqrt(x**2 + y**2) / (size / 2)  # Normalized radius 0.0-1.0
        self.mask = self.r_map <= 1.0  # Plasma is only inside the circle

        # Initial q-profile (Safety Factor)
        # q(r) usually rises from ~1.0 at core to ~4.0 at edge
        self.q0 = 1.0
        self.qa = 3.0
        self.update_q_profile(0.0)  # 0.0 = no extra modification

    def update_q_profile(self, current_drive_action: float) -> None:
        """
        Modify the magnetic shear (twisting of field lines) via current drive.

        current_drive: -1.0 to 1.0 (non-inductive current drive).
        """
        # Physical effect: Current drive changes q at the center/edge
        mod_q0 = self.q0 - (0.2 * current_drive_action)
        mod_qa = self.qa + (0.5 * current_drive_action)

        # Parabolic q-profile: q(r) = q0 + (qa-q0)*r^2
        self.q_map = mod_q0 + (mod_qa - mod_q0) * (self.r_map**2)

    def get_rational_surfaces(self) -> BoolArray:
        """
        Return a boolean map of where magnetic islands are likely to form.

        Resonances at q = 1.5, 2.0, 2.5, 3.0.
        """
        resonances = [1.5, 2.0, 2.5, 3.0]
        danger_map = np.zeros((self.size, self.size), dtype=bool)

        for res in resonances:
            # Bandwidth of resonance (island width)
            island_width = 0.05
            mask = (np.abs(self.q_map - res) < island_width) & self.mask
            danger_map = np.logical_or(danger_map, mask)

        return danger_map


TokamakTopoloy = TokamakTopology  # deprecated alias


class Plasma2D:
    """
    2D Diffusive-Reaction Model on a Poloidal Cross-section.

    Parameters
    ----------
    topology : TokamakTopology
        Magnetic geometry.
    gyro_surrogate : Any, optional
        Reduced gyrokinetic surrogate hook.
    n_e : float
        Electron density [m^-3]. Default 1e20 (ITER-like).
    Z_eff : float
        Effective ion charge. Default 1.5.
    """

    def __init__(
        self,
        topology: TokamakTopology,
        gyro_surrogate: Any = None,
        n_e: float = 1.0e20,
        Z_eff: float = 1.5,
    ) -> None:
        """Start a plasma with zero temperature on ``topology``.

        Parameters
        ----------
        topology
            Magnetic topology with the radius map and the plasma mask.
        gyro_surrogate
            Optional turbulent-transport surrogate.
        n_e
            Electron density [m^-3], finite and not negative.
        Z_eff
            Effective charge, finite and not negative.
        """
        self.topo = topology
        self.T = np.zeros((GRID_SIZE, GRID_SIZE))  # Temperature Map [keV]
        self.T_core_hist: list[float] = []
        self._gyro_surrogate = gyro_surrogate
        self.n_e = _require_non_negative_finite("n_e", n_e)
        self.Z_eff = _require_non_negative_finite("Z_eff", Z_eff)

    def step(self, action: float) -> tuple[FloatArray, float]:
        """
        Evolves plasma for one time step.

        action: Control signal for current drive (modifies q-profile).
        """
        # 1. Update Topology (Magnetic Geometry)
        self.topo.update_q_profile(action)
        danger_zones = self.topo.get_rational_surfaces()

        # 2. Source Term (Core Heating)
        # Gaussian heating at center
        center = GRID_SIZE // 2
        self.T[center, center] += 5.0

        # 3. Diffusion with Topological Instability
        # D = D_base + D_turb (where q is rational)
        D_base = 0.01
        D_turb = 0.5  # High diffusion in islands

        diffusivity = np.ones_like(self.T) * D_base
        diffusivity[danger_zones] = D_turb  # Islands are leaky!
        if self._gyro_surrogate is not None:
            # Optional reduced gyrokinetic surrogate hook.
            correction = np.asarray(
                self._gyro_surrogate(self.T, self.topo.q_map, danger_zones),
                dtype=float,
            )
            if correction.shape != self.T.shape:
                raise ValueError(f"gyro_surrogate correction shape must be {self.T.shape}, got {correction.shape}")
            correction = np.nan_to_num(correction, nan=1.0, posinf=2.0, neginf=0.5)
            np.clip(correction, 0.2, 5.0, out=correction)
            diffusivity *= correction

        # Laplacian (Finite Difference)
        T_up = np.roll(self.T, -1, axis=0)
        T_down = np.roll(self.T, 1, axis=0)
        T_left = np.roll(self.T, -1, axis=1)
        T_right = np.roll(self.T, 1, axis=1)

        laplacian = T_up + T_down + T_left + T_right - 4 * self.T

        # Update T
        # Bremsstrahlung Radiation Loss: P_br = 5.35e-37 * n_e^2 * Z_eff * sqrt(Te) [W/m^3]
        # Reference: Wesson, Tokamaks (2011), Ch. 14, Eq. 14.5.1
        # Scaled by 1e-6 to match the normalized units of the 2D diffusion model.
        radiation = 5.35e-37 * (self.n_e**2) * self.Z_eff * np.sqrt(np.maximum(self.T, 1e-6)) * 1e-6
        self.T += diffusivity * laplacian - radiation

        # Boundary Condition (Cold Walls)
        self.T[~self.topo.mask] = 0.0
        np.clip(self.T, 0, 100.0, out=self.T)  # Saturation limit (Physical Ceiling)

        # Metrics
        core_temp = self.T[center, center]
        avg_temp = np.mean(self.T[self.topo.mask])
        self.T_core_hist.append(core_temp)

        return self.T.flatten(), avg_temp


class SimpleNeuralNet:
    """
    A lightweight Multi-Layer Perceptron (MLP) written in numpy.

    Implements a Policy Network for Continuous Control.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        *,
        rng: np.random.Generator,
    ) -> None:
        """Draw both weight matrices from ``rng``, scaled by their input size, with zero biases."""
        # Xavier Initialization
        self.W1 = rng.standard_normal((input_size, hidden_size)) * np.sqrt(1 / input_size)
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = rng.standard_normal((hidden_size, output_size)) * np.sqrt(1 / hidden_size)
        self.b2 = np.zeros((1, output_size))

    def forward(self, x: AnyFloatArray) -> FloatArray:
        """Forward pass of the two-layer tanh surrogate network.

        Parameters
        ----------
        x
            Input batch of shape ``(batch, input)``.

        Returns
        -------
        FloatArray
            The tanh-bounded action output in ``[-1, 1]``.
        """
        # x shape: (batch, input)
        self.z1 = np.dot(x, self.W1) + self.b1
        self.a1 = np.tanh(self.z1)  # Activation
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.out = np.tanh(self.z2)  # Output -1 to 1 (Action)
        return np.asarray(self.out)

    def train_step(self, x: AnyFloatArray, target_action: Any, advantage: float) -> float:
        """
        Simplified Policy Gradient update (REINFORCE-like).

        We want to move the output closer to 'target_action' scaled by 'advantage'.
        """
        # Forward pass (updates internal activations for backward pass)
        self.forward(x)

        # Gradient of MSE loss: L = (pred - target)^2
        # For RL, treat 'target' as (pred + noise * advantage)

        grad_out = -(advantage)  # If advantage > 0, increase output

        # Backprop through tanh output
        d_z2 = grad_out * (1 - self.out**2)
        d_W2 = np.dot(self.a1.T, d_z2)
        d_b2 = np.sum(d_z2, axis=0, keepdims=True)

        d_a1 = np.dot(d_z2, self.W2.T)
        d_z1 = d_a1 * (1 - self.a1**2)
        d_W1 = np.dot(x.T, d_z1)
        d_b1 = np.sum(d_z1, axis=0, keepdims=True)

        # Update Weights
        self.W1 -= LEARNING_RATE * d_W1
        self.b1 -= LEARNING_RATE * d_b1
        self.W2 -= LEARNING_RATE * d_W2
        self.b2 -= LEARNING_RATE * d_b2

        return float(np.mean(np.abs(grad_out)))


def run_digital_twin(
    time_steps: int = TIME_STEPS,
    seed: int = 42,
    save_plot: bool = True,
    output_path: str = "Tokamak_Digital_Twin.png",
    verbose: bool = True,
    gyro_surrogate: Any = None,
    chaos_monkey: bool = False,
    sensor_dropout_prob: float = 0.0,
    sensor_noise_std: float = 0.0,
    sensor_bias_std: float = 0.0,
    sensor_drift_std: float = 0.0,
    sensor_thermal_lag_tau: float = 0.05,
    dt: float = 0.001,
    actuator_bias: float = 0.0,
    actuator_drift_std: float = 0.0,
    actuator_tau_steps: float = 0.0,
    actuator_rate_limit: float = 2.0,
    n_e: float = 1.0e20,
    Z_eff: float = 1.5,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """
    Run deterministic digital-twin control simulation.

    Returns a summary dict so callers can use the simulation without relying on
    console text or plot artifacts. Computed NumPy reward/advantage scalars
    are normalized to Python floats at the history and network boundaries.
    """
    steps = int(time_steps)
    if steps < 1:
        raise ValueError("time_steps must be >= 1.")
    chaos_monkey = bool(chaos_monkey)
    sensor_dropout_prob = float(sensor_dropout_prob)
    sensor_noise_std = _require_non_negative_finite("sensor_noise_std", sensor_noise_std)
    sensor_bias_std = _require_non_negative_finite("sensor_bias_std", sensor_bias_std)
    sensor_drift_std = _require_non_negative_finite("sensor_drift_std", sensor_drift_std)
    sensor_thermal_lag_tau = _require_non_negative_finite("sensor_thermal_lag_tau", sensor_thermal_lag_tau)
    dt = _require_positive_float("dt", dt)
    actuator_bias = _require_finite("actuator_bias", actuator_bias)
    actuator_drift_std = _require_non_negative_finite("actuator_drift_std", actuator_drift_std)
    actuator_tau_steps = _require_non_negative_finite("actuator_tau_steps", actuator_tau_steps)
    actuator_rate_limit = _require_non_negative_finite("actuator_rate_limit", actuator_rate_limit)
    n_e = _require_non_negative_finite("n_e", n_e)
    Z_eff = _require_non_negative_finite("Z_eff", Z_eff)
    if not np.isfinite(sensor_dropout_prob) or sensor_dropout_prob < 0.0 or sensor_dropout_prob > 1.0:
        raise ValueError("sensor_dropout_prob must be finite and in [0, 1].")
    local_rng = _resolve_rng(seed=int(seed), rng=rng)
    if verbose:
        logger.info("--- SCPN 2D TOKAMAK DIGITAL TWIN + NEURAL CONTROL ---")

    topo = TokamakTopology()
    plasma = Plasma2D(topo, gyro_surrogate=gyro_surrogate, n_e=n_e, Z_eff=Z_eff)

    state_dim = GRID_SIZE  # midplane radial samples
    brain = SimpleNeuralNet(state_dim, HIDDEN_SIZE, 1, rng=local_rng)

    history_rewards: list[float] = []
    history_actions: list[float] = []
    history_commanded_actions: list[float] = []
    actuator_lag_history: list[float] = []
    sensor_dropouts_total = 0
    sensor_bias = np.zeros(state_dim, dtype=float)
    if sensor_bias_std > 0.0:
        sensor_bias[:] = local_rng.normal(0.0, sensor_bias_std, size=state_dim)

    # Thermal lag state (first-order filter)
    # tau_TC = 50ms typical for thermocouple
    sensor_state_lagged = np.zeros(state_dim, dtype=float)
    sensor_alpha = 1.0 if sensor_thermal_lag_tau <= 0.0 else float(1.0 - np.exp(-dt / sensor_thermal_lag_tau))

    sensor_bias_mean_abs_history: list[float] = []
    sensor_bias_max_abs_history: list[float] = []
    actuator_bias_state = float(actuator_bias)
    actuator_applied_action = 0.0
    actuator_bias_mean_abs_history: list[float] = []
    actuator_bias_max_abs_history: list[float] = []
    actuator_rate_clipped_steps = 0
    actuator_saturation_count = 0
    actuator_alpha = 1.0 if actuator_tau_steps <= 0.0 else float(1.0 - np.exp(-1.0 / actuator_tau_steps))

    if verbose:
        logger.info(f"Training Neural Network for {steps} steps...")

    for t in range(steps):
        # 1. Observe State (Midplane Profile)
        midplane_idx = GRID_SIZE // 2
        true_profile = np.asarray(plasma.T[midplane_idx, :], dtype=float)

        # Apply thermal lag
        sensor_state_lagged += sensor_alpha * (true_profile - sensor_state_lagged)
        state_vector = sensor_state_lagged.reshape(1, -1).copy()

        if sensor_drift_std > 0.0:
            sensor_bias += np.asarray(local_rng.normal(0.0, sensor_drift_std, size=sensor_bias.shape), dtype=float)
        if sensor_bias_std > 0.0 or sensor_drift_std > 0.0:
            state_vector += sensor_bias.reshape(1, -1)
        if chaos_monkey:
            if sensor_noise_std > 0.0:
                state_vector += local_rng.normal(0.0, sensor_noise_std, size=state_vector.shape)
            if sensor_dropout_prob > 0.0:
                dropout_mask = local_rng.random(state_vector.shape[1]) < sensor_dropout_prob
                dropped = int(np.sum(dropout_mask, dtype=np.int64))
                if dropped > 0:
                    state_vector[0, dropout_mask] = 0.0
                    sensor_dropouts_total += dropped
            np.nan_to_num(state_vector, copy=False, nan=0.0, posinf=100.0, neginf=0.0)
        sensor_bias_abs = np.abs(sensor_bias)
        sensor_bias_mean_abs_history.append(float(np.mean(sensor_bias_abs)) if sensor_bias_abs.size else 0.0)
        sensor_bias_max_abs_history.append(float(np.max(sensor_bias_abs)) if sensor_bias_abs.size else 0.0)

        # 2. Action (Explore vs Exploit)
        # Add exploration noise
        noise = float(local_rng.normal(0.0, 0.2))
        raw_action = brain.forward(state_vector)
        commanded_action = float(np.clip(raw_action + noise, -1.0, 1.0)[0, 0])
        if actuator_drift_std > 0.0:
            actuator_bias_state += float(local_rng.normal(0.0, actuator_drift_std))
        requested_action = commanded_action + actuator_bias_state
        clipped_requested_action = float(np.clip(requested_action, -1.0, 1.0))
        if clipped_requested_action != requested_action:
            actuator_saturation_count += 1
        lagged_action = actuator_applied_action + actuator_alpha * (clipped_requested_action - actuator_applied_action)
        delta_action = lagged_action - actuator_applied_action
        limited_delta_action = float(np.clip(delta_action, -actuator_rate_limit, actuator_rate_limit))
        if abs(limited_delta_action - delta_action) > 1.0e-12:
            actuator_rate_clipped_steps += 1
        actuator_applied_action = float(np.clip(actuator_applied_action + limited_delta_action, -1.0, 1.0))
        action = actuator_applied_action
        actuator_lag_history.append(float(abs(commanded_action - action)))
        actuator_bias_abs = abs(actuator_bias_state)
        actuator_bias_mean_abs_history.append(float(actuator_bias_abs))
        actuator_bias_max_abs_history.append(float(actuator_bias_abs))

        # 3. Physics Step
        _, avg_temp = plasma.step(action)

        # Reward: high temperature minus island-driven instability penalty
        islands_area = np.sum(topo.get_rational_surfaces())
        reward = avg_temp - (islands_area * 0.05)

        # 5. Learn (On-Policy / Immediate)
        # If reward is better than recent average, encourage this action direction
        baseline = np.mean(history_rewards[-50:]) if len(history_rewards) > 50 else 0
        advantage = float((reward - baseline) * noise)  # Python scalar at the network boundary

        loss = brain.train_step(state_vector, None, advantage)

        history_rewards.append(float(reward))
        history_actions.append(action)
        history_commanded_actions.append(commanded_action)

        if verbose and t % 500 == 0:
            n_islands = np.sum(topo.get_rational_surfaces())
            logger.info(
                f"Step {t}: AvgTemp={avg_temp:.2f} | Cmd={commanded_action:.2f} | "
                f"Applied={action:.2f} | Loss={loss:.4f} | Islands={n_islands} px"
            )

    plot_saved = False
    plot_error = None
    if save_plot and HAS_MPL:
        try:
            # --- VISUALIZATION ---
            fig = plt.figure(figsize=(15, 6))

            # 1. 2D Plasma Cross-Section (Heatmap)
            ax1 = fig.add_subplot(1, 3, 1)
            im = ax1.imshow(plasma.T, cmap="inferno", origin="lower")
            ax1.set_title("Final Plasma Cross-Section (2D)")
            plt.colorbar(im, ax=ax1, label="Temperature (keV)")

            # Overlay Magnetic Islands
            islands = topo.get_rational_surfaces()
            ax1.contour(islands, colors="cyan", levels=[0.5], linewidths=1, alpha=0.5)
            ax1.text(2, 2, "Cyan = q-Resonance (Islands)", color="cyan", fontsize=8)

            # 2. Learning Curve
            ax2 = fig.add_subplot(1, 3, 2)
            ax2.plot(history_rewards, color="orange", alpha=0.6, label="Reward")
            # Moving average
            if len(history_rewards) > 50:
                mov_avg = np.convolve(history_rewards, np.ones(50) / 50, mode="valid")
                ax2.plot(range(len(mov_avg)), mov_avg, "r-", linewidth=2, label="Moving Avg")
            ax2.set_title("Neural Network Learning Curve")
            ax2.set_xlabel("Steps")
            ax2.set_ylabel("Reward (Confinement)")
            ax2.legend()

            # 3. q-Profile and Stability
            ax3 = fig.add_subplot(1, 3, 3)
            r_axis = np.linspace(0, 1, GRID_SIZE // 2)  # Fix: Match slice size
            q_axis = topo.q_map[GRID_SIZE // 2, GRID_SIZE // 2 :]  # Radial slice
            ax3.plot(r_axis, q_axis, "b-", linewidth=2, label="Safety Factor q(r)")

            # Draw Danger Zones
            for q_res in [1.5, 2.0, 2.5, 3.0]:
                ax3.axhline(q_res, color="red", linestyle="--", alpha=0.3)
                ax3.text(0.1, q_res, f"q={q_res}", color="red", fontsize=8)

            ax3.set_title("Final Safety Factor Profile")
            ax3.set_xlabel("Normalized Radius r/a")
            ax3.set_ylabel("q")
            ax3.legend()

            plt.tight_layout()
            plt.savefig(output_path)
            plt.close(fig)
            plot_saved = True
            if verbose:
                logger.info(f"\nDigital Twin Simulation Complete. Snapshot saved: {output_path}")
        except (OSError, ValueError, RuntimeError) as exc:
            plot_error = str(exc)
            if verbose:
                logger.info(f"\nDigital Twin completed without plot artifact: {exc}")

    islands_final = int(np.sum(topo.get_rational_surfaces()))
    final_avg_temp = float(history_rewards[-1] + islands_final * 0.05) if history_rewards else 0.0
    summary = {
        "seed": int(seed),
        "steps": int(steps),
        "final_avg_temp": float(final_avg_temp),
        "final_reward": float(history_rewards[-1]) if history_rewards else 0.0,
        "final_action": float(history_actions[-1]) if history_actions else 0.0,
        "final_commanded_action": float(history_commanded_actions[-1]) if history_commanded_actions else 0.0,
        "final_applied_action": float(history_actions[-1]) if history_actions else 0.0,
        "final_islands_px": islands_final,
        "reward_mean_last_50": float(np.mean(history_rewards[-50:])) if history_rewards else 0.0,
        "chaos_monkey": chaos_monkey,
        "sensor_dropout_prob": sensor_dropout_prob,
        "sensor_noise_std": sensor_noise_std,
        "sensor_bias_std": sensor_bias_std,
        "sensor_drift_std": sensor_drift_std,
        "actuator_bias": actuator_bias,
        "actuator_drift_std": actuator_drift_std,
        "actuator_tau_steps": actuator_tau_steps,
        "actuator_rate_limit": actuator_rate_limit,
        "n_e": n_e,
        "Z_eff": Z_eff,
        "sensor_dropouts_total": int(sensor_dropouts_total),
        "sensor_dropout_rate": float(sensor_dropouts_total / (steps * GRID_SIZE)),
        "sensor_bias_mean_abs": float(np.mean(sensor_bias_mean_abs_history)) if sensor_bias_mean_abs_history else 0.0,
        "sensor_bias_max_abs": float(np.max(sensor_bias_max_abs_history)) if sensor_bias_max_abs_history else 0.0,
        "actuator_bias_mean_abs": (
            float(np.mean(actuator_bias_mean_abs_history)) if actuator_bias_mean_abs_history else 0.0
        ),
        "actuator_bias_max_abs": float(np.max(actuator_bias_max_abs_history)) if actuator_bias_max_abs_history else 0.0,
        "max_abs_actuator_lag": float(np.max(actuator_lag_history)) if actuator_lag_history else 0.0,
        "mean_abs_actuator_lag": float(np.mean(actuator_lag_history)) if actuator_lag_history else 0.0,
        "actuator_rate_clipped_steps": int(actuator_rate_clipped_steps),
        "actuator_saturation_count": int(actuator_saturation_count),
        "plot_saved": bool(plot_saved),
        "plot_error": plot_error,
    }
    return summary


def run_digital_twin_ids(
    *,
    machine: str = "ITER",
    shot: int = 0,
    run: int = 0,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run digital twin and return IDS-like equilibrium payload."""
    summary = run_digital_twin(**kwargs)
    return dict(
        digital_twin_summary_to_ids(
            summary,
            machine=machine,
            shot=shot,
            run=run,
        )
    )


def run_digital_twin_ids_history(
    history_steps: Sequence[int],
    *,
    machine: str = "ITER",
    shot: int = 0,
    run: int = 0,
    seed: int = 42,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run digital twin at multiple horizons and return IDS-like payload sequence."""
    if "time_steps" in kwargs:
        raise ValueError("time_steps is controlled by history_steps in history mode.")
    if isinstance(history_steps, (str, bytes, bytearray)) or not isinstance(history_steps, Sequence):
        raise ValueError("history_steps must be a sequence of positive integers.")
    if len(history_steps) == 0:
        raise ValueError("history_steps must contain at least one step count.")

    snapshots = _run_digital_twin_history_snapshots(
        history_steps=history_steps,
        seed=seed,
        **kwargs,
    )

    return dict(
        digital_twin_history_to_ids(
            snapshots,
            machine=machine,
            shot=shot,
            run=run,
        )
    )


def run_digital_twin_ids_pulse(
    history_steps: Sequence[int],
    *,
    machine: str = "ITER",
    shot: int = 0,
    run: int = 0,
    seed: int = 42,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run digital twin at multiple horizons and return pulse-style IDS container."""
    if "time_steps" in kwargs:
        raise ValueError("time_steps is controlled by history_steps in pulse mode.")

    snapshots = _run_digital_twin_history_snapshots(
        history_steps=history_steps,
        seed=seed,
        **kwargs,
    )
    return dict(
        digital_twin_history_to_ids_pulse(
            snapshots,
            machine=machine,
            shot=shot,
            run=run,
        )
    )


def _run_digital_twin_history_snapshots(
    *,
    history_steps: Sequence[int],
    seed: int,
    **kwargs: Any,
) -> list[dict[str, object]]:
    """Run the twin once for every step count, each time from the same seed."""
    if isinstance(history_steps, (str, bytes, bytearray)) or not isinstance(history_steps, Sequence):
        raise ValueError("history_steps must be a sequence of positive integers.")
    if len(history_steps) == 0:
        raise ValueError("history_steps must contain at least one step count.")

    snapshots: list[dict[str, object]] = []
    base_seed = int(seed)
    for idx, step in enumerate(history_steps):
        if isinstance(step, bool) or not isinstance(step, int):
            raise ValueError(f"history_steps[{idx}] must be a positive integer.")
        if int(step) < 1:
            raise ValueError(f"history_steps[{idx}] must be >= 1.")
        summary = run_digital_twin(
            time_steps=int(step),
            seed=base_seed,
            **kwargs,
        )
        snapshots.append(summary)
    return snapshots


if __name__ == "__main__":
    run_digital_twin()
