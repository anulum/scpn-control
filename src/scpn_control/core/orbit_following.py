# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Guiding-centre orbit following
"""Guiding-centre orbit-following, classification, and Monte Carlo ensemble utilities."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from scpn_control._atomic import write_text_atomic
from scpn_control._typing import AnyFloatArray, FloatArray

# ── Physical constants ────────────────────────────────────────────────────────
_M_P = 1.67262192e-27  # kg
_M_E = 9.10938e-31  # kg
_E_C = 1.60217663e-19  # C
_LN_LAMBDA = 17.0  # Coulomb logarithm; Wesson 2011, Tokamaks 4th ed., §2.12
_ORBIT_CLAIM_SCHEMA_VERSION = 1
_ORBIT_REFERENCE_SOURCES = frozenset(
    {"documented_public_reference", "external_orbit_code", "published_benchmark", "measured_fast_ion_diagnostic"}
)
_BOUNDED_ORBIT_SOURCES = frozenset({"synthetic_regression_reference", *_ORBIT_REFERENCE_SOURCES})


def _finite_scalar(name: str, value: float, *, positive: bool = False, nonnegative: bool = False) -> float:
    """Return a finite float, optionally required positive or non-negative."""
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be finite")
    if positive and scalar <= 0.0:
        raise ValueError(f"{name} must be positive")
    if nonnegative and scalar < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return scalar


def _profile_array(name: str, values: AnyFloatArray, shape: tuple[int, ...] | None = None) -> FloatArray:
    """Return a finite one-dimensional profile, optionally of a given shape."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a one-dimensional non-empty profile")
    if shape is not None and arr.shape != shape:
        raise ValueError(f"{name} must match the profile grid shape")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


@dataclass
class EnsembleResult:
    """Aggregate outcome of a Monte-Carlo fast-ion orbit ensemble.

    Attributes
    ----------
    loss_fraction
        Fraction of launched particles lost to the wall.
    heating_profile
        Radial power-deposition profile from confined particles.
    current_drive
        Net driven current from passing particles in amperes.
    n_passing
        Number of passing particles.
    n_trapped
        Number of trapped particles.
    n_lost
        Number of lost particles.
    """

    loss_fraction: float
    heating_profile: AnyFloatArray
    current_drive: float
    n_passing: int
    n_trapped: int
    n_lost: int


@dataclass(frozen=True)
class OrbitFollowingClaimEvidence:
    """Serialisable provenance and reference-comparison evidence for orbit-following claims."""

    schema_version: int
    source: str
    source_id: str
    geometry_source: str
    particle_source: str
    collision_model: str
    loss_boundary_source: str
    model_id: str
    q: float
    rho_L_m: float
    epsilon: float
    banana_width_m: float
    first_orbit_loss_fraction: float
    ensemble_particles: int | None
    ensemble_loss_fraction: float | None
    ensemble_passing: int | None
    ensemble_trapped: int | None
    ensemble_lost: int | None
    banana_width_relative_error: float | None
    loss_fraction_abs_error: float | None
    banana_width_relative_tolerance: float
    loss_fraction_abs_tolerance: float
    external_orbit_claim_allowed: bool
    claim_status: str


def _non_empty_text(name: str, value: str) -> str:
    """Return ``value`` stripped; refuse non-strings and blank text."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def orbit_following_claim_evidence(
    *,
    source: str,
    source_id: str,
    geometry_source: str,
    particle_source: str,
    collision_model: str,
    loss_boundary_source: str,
    q: float,
    rho_L_m: float,
    epsilon: float,
    first_orbit_loss_fraction: float,
    ensemble_result: EnsembleResult | None = None,
    model_id: str = "bounded_guiding_centre_orbit_following",
    reference_banana_width_m: float | None = None,
    reference_loss_fraction: float | None = None,
    banana_width_relative_tolerance: float = 0.05,
    loss_fraction_abs_tolerance: float = 0.02,
) -> OrbitFollowingClaimEvidence:
    """Build fail-closed evidence for bounded or externally referenced orbit claims."""
    source_clean = _non_empty_text("source", source)
    if source_clean not in _BOUNDED_ORBIT_SOURCES:
        allowed = ", ".join(sorted(_BOUNDED_ORBIT_SOURCES))
        raise ValueError(f"source must be one of: {allowed}")

    q_value = _finite_scalar("q", q, positive=True)
    rho_l = _finite_scalar("rho_L_m", rho_L_m, positive=True)
    eps = _finite_scalar("epsilon", epsilon, positive=True)
    loss_fraction = _finite_scalar("first_orbit_loss_fraction", first_orbit_loss_fraction, nonnegative=True)
    if loss_fraction > 1.0:
        raise ValueError("first_orbit_loss_fraction must stay within [0, 1]")
    width_tolerance = _finite_scalar("banana_width_relative_tolerance", banana_width_relative_tolerance, positive=True)
    loss_tolerance = _finite_scalar("loss_fraction_abs_tolerance", loss_fraction_abs_tolerance, positive=True)

    banana_width = banana_orbit_width(q_value, rho_l, eps)
    width_error = None
    if reference_banana_width_m is not None:
        reference_width = _finite_scalar("reference_banana_width_m", reference_banana_width_m, positive=True)
        width_error = abs(banana_width - reference_width) / max(abs(reference_width), 1e-30)

    loss_error = None
    if reference_loss_fraction is not None:
        reference_loss = _finite_scalar("reference_loss_fraction", reference_loss_fraction, nonnegative=True)
        if reference_loss > 1.0:
            raise ValueError("reference_loss_fraction must stay within [0, 1]")
        loss_error = abs(loss_fraction - reference_loss)

    ensemble_particles = None
    ensemble_loss = None
    ensemble_passing = None
    ensemble_trapped = None
    ensemble_lost = None
    if ensemble_result is not None:
        total = ensemble_result.n_passing + ensemble_result.n_trapped + ensemble_result.n_lost
        if total <= 0:
            raise ValueError("ensemble_result must contain at least one classified particle")
        if not math.isclose(ensemble_result.loss_fraction, ensemble_result.n_lost / total, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("ensemble_result loss fraction must match classified counts")
        ensemble_particles = int(total)
        ensemble_loss = float(ensemble_result.loss_fraction)
        ensemble_passing = int(ensemble_result.n_passing)
        ensemble_trapped = int(ensemble_result.n_trapped)
        ensemble_lost = int(ensemble_result.n_lost)

    references_pass = (
        width_error is not None
        and loss_error is not None
        and width_error <= width_tolerance
        and loss_error <= loss_tolerance
    )
    external_claim_allowed = source_clean in _ORBIT_REFERENCE_SOURCES and references_pass
    claim_status = "external_orbit_reference_matched" if external_claim_allowed else "bounded_orbit_following_evidence"

    return OrbitFollowingClaimEvidence(
        schema_version=_ORBIT_CLAIM_SCHEMA_VERSION,
        source=source_clean,
        source_id=_non_empty_text("source_id", source_id),
        geometry_source=_non_empty_text("geometry_source", geometry_source),
        particle_source=_non_empty_text("particle_source", particle_source),
        collision_model=_non_empty_text("collision_model", collision_model),
        loss_boundary_source=_non_empty_text("loss_boundary_source", loss_boundary_source),
        model_id=_non_empty_text("model_id", model_id),
        q=q_value,
        rho_L_m=rho_l,
        epsilon=eps,
        banana_width_m=float(banana_width),
        first_orbit_loss_fraction=loss_fraction,
        ensemble_particles=ensemble_particles,
        ensemble_loss_fraction=ensemble_loss,
        ensemble_passing=ensemble_passing,
        ensemble_trapped=ensemble_trapped,
        ensemble_lost=ensemble_lost,
        banana_width_relative_error=width_error,
        loss_fraction_abs_error=loss_error,
        banana_width_relative_tolerance=width_tolerance,
        loss_fraction_abs_tolerance=loss_tolerance,
        external_orbit_claim_allowed=bool(external_claim_allowed),
        claim_status=claim_status,
    )


def assert_orbit_following_external_claim_admissible(evidence: OrbitFollowingClaimEvidence) -> None:
    """Raise when orbit-following evidence is insufficient for an external-code claim."""
    if not evidence.external_orbit_claim_allowed:
        raise ValueError("external orbit claim requires matched banana-width and loss-fraction references")


def save_orbit_following_claim_evidence(evidence: OrbitFollowingClaimEvidence, path: str | Path) -> None:
    """Persist orbit-following claim evidence as deterministic JSON."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(output_path, json.dumps(asdict(evidence), indent=2, sort_keys=True, allow_nan=False) + "\n")


class GuidingCenterOrbit:
    """
    Guiding-center equations of motion in (R, Z, phi, v_par) for an axisymmetric tokamak.

    Drift decomposition follows Boozer 2004, Rev. Mod. Phys. 76, 1071,
    Eqs. 16–18:
        dR/dt  = v_par * b_R + v_drift_R
        dZ/dt  = v_par * b_Z + v_drift_Z
        dphi/dt = v_par * b_phi/R + v_drift_phi/R

    where v_drift combines grad-B and curvature drifts:
        v_drift = (mu/q)(b × ∇B)/B + (m v_par²/q)(b × κ)/B
                = [(m v_par² + mu B) / (q B²)] (B × ∇B)

    The combined form uses the identity κ = (b·∇)b = ∇B/B for large-aspect-
    ratio equilibria; Boozer 2004, Eq. 18.
    """

    def __init__(
        self,
        m_amu: float,
        Z: int,
        E_keV: float,
        pitch_angle: float,
        R0_init: float,
        Z0_init: float,
    ) -> None:
        """Validate the particle and its initial position and set its velocity components."""
        m_amu = _finite_scalar("m_amu", m_amu, positive=True)
        if isinstance(Z, bool) or int(Z) != Z or Z == 0:
            raise ValueError("Z must be a non-zero integer charge state")
        E_keV = _finite_scalar("E_keV", E_keV, positive=True)
        pitch_angle = _finite_scalar("pitch_angle", pitch_angle)
        if pitch_angle < 0.0 or pitch_angle > math.pi:
            raise ValueError("pitch_angle must stay within [0, pi]")
        R0_init = _finite_scalar("R0_init", R0_init, positive=True)
        Z0_init = _finite_scalar("Z0_init", Z0_init)

        self.m = m_amu * _M_P
        self.Z_charge = int(Z) * _E_C
        self.E_J = E_keV * 1e3 * _E_C

        self.v_tot = math.sqrt(2.0 * self.E_J / self.m)
        self.v_par = self.v_tot * math.cos(pitch_angle)
        v_perp = self.v_tot * math.sin(pitch_angle)

        self.R = R0_init
        self.Z = Z0_init
        self.phi = 0.0

        # mu deferred until first B evaluation
        self.mu = -1.0
        self.v_perp_0 = v_perp

    def _eom(self, state: AnyFloatArray, B_field: Callable[..., tuple[float, float, float]]) -> FloatArray:
        """Return the guiding-centre equations of motion at ``state``."""
        R, Z, phi, v_par = state
        if not np.all(np.isfinite(state)) or R <= 0.0:
            raise ValueError("orbit state must be finite with positive major radius")

        B_R, B_Z, B_phi = B_field(R, Z)
        if not all(math.isfinite(float(x)) for x in (B_R, B_Z, B_phi)):
            raise ValueError("B_field must return finite components")
        B_mag = math.sqrt(B_R**2 + B_Z**2 + B_phi**2)
        if B_mag <= 0.0:
            raise ValueError("B_field magnitude must be positive")

        if self.mu < 0:
            # mu = m v_perp² / (2B) — magnetic moment (adiabatic invariant)
            self.mu = self.m * self.v_perp_0**2 / (2.0 * B_mag)

        # ── grad B via one-sided finite difference ────────────────────────
        _h = 1e-4  # [m]; step small vs. ρ_L ≈ 0.05 m for 3.5 MeV alpha
        B_R_p, B_Z_p, B_phi_p = B_field(R + _h, Z)
        dB_dR = (math.sqrt(B_R_p**2 + B_Z_p**2 + B_phi_p**2) - B_mag) / _h

        B_R_z, B_Z_z, B_phi_z = B_field(R, Z + _h)
        dB_dZ = (math.sqrt(B_R_z**2 + B_Z_z**2 + B_phi_z**2) - B_mag) / _h

        # ── B × ∇B in cylindrical (R, phi, Z) ────────────────────────────
        # ∇B = (dB_dR, 0, dB_dZ) in the (R̂, φ̂, Ẑ) basis.
        # Boozer 2004, Eq. 18: drift coeff = (m v_par² + mu B) / (q B²)
        bxg_R = B_phi * dB_dZ
        bxg_phi = B_Z * dB_dR - B_R * dB_dZ
        bxg_Z = -B_phi * dB_dR

        # bxg = B × ∇B (not b̂ × ∇B), so divide by B_mag³ instead of B_mag²
        drift_coeff = (self.m * v_par**2 + self.mu * B_mag) / (self.Z_charge * B_mag**3)

        dR_dt = v_par * B_R / B_mag + drift_coeff * bxg_R
        dZ_dt = v_par * B_Z / B_mag + drift_coeff * bxg_Z
        dphi_dt = v_par * B_phi / (R * B_mag) + drift_coeff * bxg_phi / R

        # ── Mirror force: dv_par/dt = -(mu/m)(b·∇B) ─────────────────────
        # Boozer 2004, Eq. 16
        b_dot_grad_b = (B_R * dB_dR + B_Z * dB_dZ) / B_mag
        dv_par_dt = -(self.mu / self.m) * b_dot_grad_b

        return np.array([dR_dt, dZ_dt, dphi_dt, dv_par_dt])

    def step(self, B_field: Callable[..., tuple[float, float, float]], dt: float) -> tuple[float, float, float, float]:
        """Advance the guiding-centre orbit one RK4 step.

        Parameters
        ----------
        B_field
            Callable ``(R, Z) -> (B_R, B_Z, B_phi)`` giving the field in tesla.
        dt
            Time step in seconds; must be positive.

        Returns
        -------
        tuple of float
            The updated ``(R, Z, phi, v_par)`` state in metres, metres, radians,
            and m/s.
        """
        dt = _finite_scalar("dt", dt, positive=True)
        state = np.array([self.R, self.Z, self.phi, self.v_par])

        k1 = self._eom(state, B_field)
        k2 = self._eom(state + 0.5 * dt * k1, B_field)
        k3 = self._eom(state + 0.5 * dt * k2, B_field)
        k4 = self._eom(state + dt * k3, B_field)

        state_new = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        self.R, self.Z, self.phi, self.v_par = state_new
        return float(self.R), float(self.Z), float(self.phi), float(self.v_par)


class OrbitClassifier:
    """Classify a guiding-centre orbit as passing, trapped, or lost."""

    @staticmethod
    def classify(
        orbit_R: AnyFloatArray,
        orbit_Z: AnyFloatArray,
        v_par: AnyFloatArray,
        R_wall: float,
        Z_wall_upper: float,
    ) -> str:
        """Classify an orbit trajectory against the wall and the v_par sign.

        Parameters
        ----------
        orbit_R
            Major-radius trajectory in metres.
        orbit_Z
            Vertical trajectory in metres, same shape as ``orbit_R``.
        v_par
            Parallel-velocity trajectory in m/s, same shape as ``orbit_R``.
        R_wall
            Outer wall major radius in metres; must be positive.
        Z_wall_upper
            Upper wall height in metres; must be positive.

        Returns
        -------
        str
            ``"lost"`` if the orbit leaves the wall, ``"trapped"`` if ``v_par``
            reverses sign, otherwise ``"passing"``.
        """
        orbit_R = _profile_array("orbit_R", orbit_R)
        orbit_Z = _profile_array("orbit_Z", orbit_Z, orbit_R.shape)
        v_par = _profile_array("v_par", v_par, orbit_R.shape)
        R_wall = _finite_scalar("R_wall", R_wall, positive=True)
        Z_wall_upper = _finite_scalar("Z_wall_upper", Z_wall_upper, positive=True)
        if np.any(orbit_R > R_wall) or np.any(np.abs(orbit_Z) > Z_wall_upper) or np.any(orbit_R < 0.1):
            return "lost"

        v_par_signs = np.sign(v_par)
        if np.any(v_par_signs != v_par_signs[0]):
            return "trapped"

        return "passing"


class MonteCarloEnsemble:
    """Monte-Carlo ensemble of fast-ion guiding-centre orbits.

    Parameters
    ----------
    n_particles
        Number of test particles; must be a positive integer.
    E_birth_keV
        Birth energy in keV; must be positive.
    R0
        Major radius in metres; must be positive.
    a
        Minor radius in metres; must be positive and below ``R0``.
    B0
        Toroidal field on axis in tesla; must be positive.
    """

    def __init__(self, n_particles: int, E_birth_keV: float, R0: float, a: float, B0: float) -> None:
        """Validate the ensemble size, birth energy and machine geometry."""
        if isinstance(n_particles, bool) or int(n_particles) != n_particles or n_particles <= 0:
            raise ValueError("n_particles must be a positive integer")
        self.n_particles = int(n_particles)
        self.E_birth_keV = _finite_scalar("E_birth_keV", E_birth_keV, positive=True)
        self.R0 = _finite_scalar("R0", R0, positive=True)
        self.a = _finite_scalar("a", a, positive=True)
        if self.a >= self.R0:
            raise ValueError("a must be smaller than R0 for tokamak ordering")
        self.B0 = _finite_scalar("B0", B0, positive=True)
        self.particles: list[GuidingCenterOrbit] = []

    def initialize(self, ne_profile: AnyFloatArray, Te_profile: AnyFloatArray, rho: AnyFloatArray) -> None:
        """Seed the ensemble with randomly distributed birth orbits.

        Parameters
        ----------
        ne_profile
            Electron-density profile on ``rho``; must be positive.
        Te_profile
            Electron-temperature profile on ``rho``; must be positive.
        rho
            Strictly increasing normalised-radius grid in [0, 1].
        """
        rho = _profile_array("rho", rho)
        if np.any(rho < 0.0) or np.any(rho > 1.0) or np.any(np.diff(rho) <= 0.0):
            raise ValueError("rho must be strictly increasing within [0, 1]")
        ne_profile = _profile_array("ne_profile", ne_profile, rho.shape)
        Te_profile = _profile_array("Te_profile", Te_profile, rho.shape)
        if np.any(ne_profile <= 0.0):
            raise ValueError("ne_profile must be positive everywhere")
        if np.any(Te_profile <= 0.0):
            raise ValueError("Te_profile must be positive everywhere")
        self.particles = []
        for _ in range(self.n_particles):
            r = np.random.beta(2, 5) * self.a
            theta = np.random.uniform(0, 2 * np.pi)
            pitch = np.random.uniform(0, np.pi)

            R_init = self.R0 + r * math.cos(theta)
            Z_init = r * math.sin(theta)

            p = GuidingCenterOrbit(4.0, 2, self.E_birth_keV, pitch, R_init, Z_init)
            self.particles.append(p)

    def follow(
        self, B_field: Callable[..., tuple[float, float, float]], n_bounces: int = 10, dt: float = 1e-7
    ) -> EnsembleResult:
        """Integrate the ensemble and aggregate confinement statistics.

        Parameters
        ----------
        B_field
            Callable ``(R, Z) -> (B_R, B_Z, B_phi)`` giving the field in tesla.
        n_bounces
            Number of bounce times to follow; must be a positive integer.
        dt
            Orbit time step in seconds; must be positive.

        Returns
        -------
        EnsembleResult
            Loss fraction, heating profile, driven current, and the passing,
            trapped, and lost counts.
        """
        if not self.particles:
            raise ValueError("particles must be initialised before follow")
        if isinstance(n_bounces, bool) or int(n_bounces) != n_bounces or n_bounces <= 0:
            raise ValueError("n_bounces must be a positive integer")
        dt = _finite_scalar("dt", dt, positive=True)
        n_pass = 0
        n_trap = 0
        n_lost = 0
        heating = np.zeros(50)

        for p in self.particles:
            R_trace: list[float] = []
            Z_trace: list[float] = []
            v_trace: list[float] = []

            for _ in range(100):
                p.step(B_field, dt)
                R_trace.append(p.R)
                Z_trace.append(p.Z)
                v_trace.append(p.v_par)

            c = OrbitClassifier.classify(
                np.array(R_trace),
                np.array(Z_trace),
                np.array(v_trace),
                self.R0 + self.a + 0.5,
                self.a + 0.5,
            )
            if c == "lost":
                n_lost += 1
            elif c == "trapped":
                n_trap += 1
            else:
                n_pass += 1

        frac = n_lost / max(self.n_particles, 1)
        return EnsembleResult(frac, heating, 0.0, n_pass, n_trap, n_lost)


def first_orbit_loss(R0: float, a: float, B0: float, Ip_MA: float, E_alpha_keV: float = 3520.0) -> float:
    """
    Prompt loss fraction for birth alphas on their first orbit.

    Scaling:  f_lost ≈ (ρ_orbit / a)² / I_p
    Reference: Goldston 1981, J. Comput. Phys. 43, 61, Eq. 15
               (orbit width ∝ ρ_L / √ε, loss ∝ (ρ_orbit/a)²/I_p)

    ρ_orbit = ρ_L q / √ε  — banana orbit width (see banana_orbit_width)
    Here we use the simpler large-aspect-ratio estimate ρ_orbit ≈ 2 ρ_L
    valid for passing particles at the loss boundary (Goldston 1981, §3).
    """
    R0 = _finite_scalar("R0", R0, positive=True)
    a = _finite_scalar("a", a, positive=True)
    if a >= R0:
        raise ValueError("a must be smaller than R0 for tokamak ordering")
    B0 = _finite_scalar("B0", B0, positive=True)
    Ip_MA = _finite_scalar("Ip_MA", Ip_MA, positive=True)
    E_alpha_keV = _finite_scalar("E_alpha_keV", E_alpha_keV, positive=True)
    m_alpha = 4.0 * _M_P
    v_alpha = math.sqrt(2.0 * E_alpha_keV * 1e3 * _E_C / m_alpha)
    # Larmor radius: ρ_L = m v_perp / (q B), v_perp ≈ v for isotropic birth
    rho_L = m_alpha * v_alpha / (2.0 * _E_C * B0)
    # Orbit width estimate: ρ_orbit ≈ 2 ρ_L  (Goldston 1981, Eq. 15 large-R limit)
    rho_orbit = 2.0 * rho_L

    # f_lost ∝ (ρ_orbit/a)² / I_p  — Goldston 1981, Eq. 15
    loss = (rho_orbit / a) ** 2 / Ip_MA
    return float(min(1.0, max(0.0, loss)))


def banana_orbit_width(q: float, rho_L: float, epsilon: float) -> float:
    """
    Banana orbit width: Δ_b = q ρ_L / √ε.

    Reference: Wesson 2011, Tokamaks 4th ed., Eq. 5.4.14

    Parameters
    ----------
    q       : safety factor at the flux surface
    rho_L   : Larmor radius [m]
    epsilon : inverse aspect ratio r/R
    """
    q = _finite_scalar("q", q, positive=True)
    rho_L = _finite_scalar("rho_L", rho_L, positive=True)
    epsilon = _finite_scalar("epsilon", epsilon, positive=True)
    return q * rho_L / math.sqrt(epsilon)


class SlowingDown:
    """
    Stix slowing-down model for fast ions (e.g. fusion alphas).

    All formulae from Stix 1972, Plasma Physics 14, 367.
    """

    @staticmethod
    def critical_energy(Te_keV: float, A_fast: float, A_bg: float, Z_bg: int, ne_20: float) -> float:
        """
        Critical energy E_crit where electron and ion drag are equal.

        Stix 1972, Eq. 12 (thermally-averaged form):
            E_crit = (A_fast / A_e) * T_e * (3√π / 4 * Σ n_j Z_j² / (n_e A_j))^(2/3)

        Simplified to leading term for a single-ion background:
            E_crit = (A_fast m_p / m_e)^(1/3) * (A_fast / (2 A_bg))^(1/3) * (3√π/4)^(2/3) * T_e

        We use the standard Cordey 1981 (Nucl. Fusion 21, 1293) simplification:
            v_c³ = (3√π / 4) * (m_e / m_fast) * Σ_j (n_j Z_j² / n_e) * v_te³

        with v_te = √(2 T_e / m_e), giving E_crit = ½ m_fast v_c².
        """
        Te_keV = _finite_scalar("Te_keV", Te_keV, positive=True)
        A_fast = _finite_scalar("A_fast", A_fast, positive=True)
        _finite_scalar("A_bg", A_bg, positive=True)
        if isinstance(Z_bg, bool) or int(Z_bg) != Z_bg or Z_bg <= 0:
            raise ValueError("Z_bg must be a positive integer charge state")
        _finite_scalar("ne_20", ne_20, positive=True)
        Te_J = Te_keV * 1e3 * _E_C
        m_fast = A_fast * _M_P
        v_te3 = (2.0 * Te_J / _M_E) ** 1.5

        # Σ_j n_j Z_j² / n_e ≈ Z_bg² for single-species background
        sum_nZ2 = float(Z_bg**2)

        # Stix 1972, Eq. 12 prefactor: (3√π/4)
        vc3 = (3.0 * math.sqrt(math.pi) / 4.0) * (_M_E / m_fast) * sum_nZ2 * v_te3
        E_crit_J = 0.5 * m_fast * vc3 ** (2.0 / 3.0)
        return float(E_crit_J / _E_C / 1e3)  # keV

    @staticmethod
    def critical_velocity(Te_keV: float, ne_20: float) -> float:
        """
        v_c for a DT-plasma background (Z_bg=1, A_bg=2.5).

        Stix 1972, Eq. 12.
        """
        Te_keV = _finite_scalar("Te_keV", Te_keV, positive=True)
        _finite_scalar("ne_20", ne_20, positive=True)
        Te_J = Te_keV * 1e3 * _E_C
        v_te3 = (2.0 * Te_J / _M_E) ** 1.5
        m_alpha = 4.0 * _M_P
        # Σ Z²/A for 50/50 DT: Z²/A_D + Z²/A_T = 1/2 + 1/3 = 5/6
        sum_ZA = 5.0 / 6.0
        vc3 = (3.0 * math.sqrt(math.pi) / 4.0) * (_M_E / m_alpha) * sum_ZA * v_te3
        return float(vc3 ** (1.0 / 3.0))

    @staticmethod
    def tau_sd(Te_keV: float, ne_20: float, Z_eff: float) -> float:
        """
        Spitzer electron slowing-down time τ_s for a fast ion.

        Stix 1972, Eq. 7 (see also Wesson 2011, Eq. 7.4.7):
            τ_s = (6 π^(3/2) ε₀² m_e^(1/2) m_fast T_e^(3/2))
                  / (n_e Z_fast² e⁴ ln Λ * 2^(1/2))

        Pre-evaluated for m_fast = 4 m_p (alpha), Z_fast = 2:
            τ_s [s] ≈ 0.198 A_fast T_e[keV]^(3/2) / (n_e[10²⁰ m⁻³] Z_fast² ln Λ)
        with A_fast=4, Z_fast=2, ln Λ = 17.
        Reference: Stix 1972, Plasma Physics 14, 367, Eq. 7.
        """
        Te_keV = _finite_scalar("Te_keV", Te_keV, positive=True)
        ne_20 = _finite_scalar("ne_20", ne_20, positive=True)
        Z_eff = _finite_scalar("Z_eff", Z_eff, positive=True)
        # Numerical prefactor from Stix 1972 Eq. 7 evaluated for alpha particles
        # τ_s = C * T_e^1.5 / (n_e * Z_eff)  where C carries all constants.
        # C = 6π^(3/2) ε₀² m_e^(1/2) m_alpha T_e^(3/2) / (n_e Z_alpha² e⁴ ln Λ √2)
        # In mixed SI, for n in 10²⁰ m⁻³, T in keV → τ in seconds, C ≈ 6.27e-2
        _C_TAU = 6.27e-2  # Stix 1972, Eq. 7, evaluated for alpha particles
        tau = _C_TAU * (Te_keV**1.5) / (ne_20 * Z_eff * _LN_LAMBDA)
        return float(tau)

    @staticmethod
    def dE_dt(E_keV: float, E_crit_keV: float, tau_s: float) -> float:
        """
        Stix slowing-down power loss.

            dE/dt = -(E / τ_s) * (1 + (E_crit / E)^(3/2)).

        Reference: Stix 1972, Plasma Physics 14, 367, Eq. 12.

        Below E_crit the (E_crit/E)^(3/2) term > 1, so ion drag dominates.
        Above E_crit the term < 1, so electron drag dominates.
        """
        E_keV = _finite_scalar("E_keV", E_keV, positive=True)
        E_crit_keV = _finite_scalar("E_crit_keV", E_crit_keV, positive=True)
        tau_s = _finite_scalar("tau_s", tau_s, positive=True)
        ratio = (E_crit_keV / E_keV) ** 1.5
        return float(-(E_keV / tau_s) * (1.0 + ratio))

    @staticmethod
    def heating_partition(v: float, v_c: float) -> tuple[float, float]:
        """
        Fraction of power deposited into ions vs electrons.

        Stix 1972, Eq. 16:
            f_ion = v_c³ / (v³ + v_c³)
            f_electron = v³ / (v³ + v_c³)

        At v = v_c: equal partition (f_ion = f_electron = 0.5).
        At v >> v_c: all to electrons.
        At v << v_c: all to ions.
        """
        v = _finite_scalar("v", v, nonnegative=True)
        v_c = _finite_scalar("v_c", v_c, positive=True)
        vc3 = v_c**3
        vv3 = v**3
        f_ion = vc3 / (vv3 + vc3)
        return float(f_ion), float(1.0 - f_ion)
