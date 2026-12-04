# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Plasma Knm.

# ──────────────────────────────────────────────────────────────────────
# SCPN Control — Plasma-Labelled Example Knm Coupling Matrix
# © 1996–2026 Miroslav Šotek. All rights reserved.
# Contact: www.anulum.li | protoscience@anulum.li
# ORCID: https://orcid.org/0009-0009-3560-0851
# License: GNU AGPL v3 | Commercial licensing available
# ──────────────────────────────────────────────────────────────────────
r"""
Illustrative plasma-labelled Knm matrices for phase-model research.

This module maps an UPDE/Kuramoto example onto a hand-selected hierarchy of
plasma-process labels. The cited literature motivates possible relationships,
but the numeric frequencies, coupling strengths, mode multipliers, and layer
mapping are not identified from reactor data or a coupled plant simulation.
They must not be treated as a reactor observer, controller, or universal law.

This plasma-labelled ontology is distinct from Paper 27's abstract layer
indices. The built-in hierarchy supports ordered reduced prefixes with one to
eight layers and one explicit sixteen-layer refinement. Other layer counts have
no defined implicit plasma mapping and are rejected; use the abstract
``build_knm_paper27`` constructor for arbitrary-size oscillator experiments.

Layer hierarchy (8-layer default)
---------------------------------
  P0  Micro-turbulence     ~μs       ITG/TEM drift-wave fluctuations
  P1  Zonal flows          ~ms       E×B flow shear (Rosenbluth–Hinton)
  P2  MHD / tearing        ~ms–s     NTM, 2/1 island dynamics
  P3  Sawtooth / ELM        10–100ms  Internal kink / peeling–ballooning
  P4  Transport barrier    ~100ms     H-mode pedestal, internal barriers
  P5  Current profile      ~s        q(ρ), l_i evolution (resistive time)
  P6  Global equilibrium   ~s        GS ψ(R,Z) reconstruction
  P7  Plasma–wall (PWI)    ~s–min    Recycling, sputtering, impurities

Coupling physics
----------------
K[i, j] is the coupling from layer i (source, row) to layer j (target,
column), the ``KnmSpec`` and ``UPDESystem.step`` convention. The built
matrices are symmetrised, so both directions of a pair carry one value.

  Micro ↔ Zonal:     Drift-wave / zonal-flow predator–prey
                      Ref: Diamond et al., Plasma Phys. Control. Fusion 47, R35 (2005)
  Zonal ↔ Transport:  E×B shear suppresses turbulent transport
                      Ref: Terry, Rev. Mod. Phys. 72, 109 (2000)
  MHD ↔ Current:      NTM driven by bootstrap current → flattens q
                      Ref: La Haye, Phys. Plasmas 13, 055501 (2006)
  Sawtooth ↔ Current: Sawtooth crash redistributes j(ρ)
                      Ref: Porcelli et al., Plasma Phys. Control. Fusion 38, 2163 (1996)
  Transport ↔ Equil:  Pressure profile feeds back to GS equilibrium
                      Ref: Lütjens et al., Comput. Phys. Commun. 97, 219 (1996)
  PWI ↔ Transport:    Edge recycling / impurities modify edge transport
                      Ref: Stangeby, "The Plasma Boundary of Magnetic Fusion Devices"

Modes
-----
``build_knm_plasma`` accepts a ``mode`` argument that biases the coupling
matrix toward the dominant instability:

  baseline : unmodified illustrative matrix
  elm      : example P3↔P4 emphasis
  ntm      : example P2↔P5 emphasis
  sawtooth : example P3↔P5 emphasis
  hybrid   : example uniform coupling increase

The biases address layers of the eight-layer hierarchy and its sixteen-layer
refinement. For the reduced prefixes with one to seven layers no bias applies,
so every mode returns the baseline matrix and does not define a distinct
model condition.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from scpn_control.phase.knm import KnmSpec

# ── 8-layer plasma hierarchy ────────────────────────────────────────

PLASMA_LAYER_NAMES: tuple[str, ...] = (
    "micro_turbulence",
    "zonal_flow",
    "mhd_tearing",
    "sawtooth_elm",
    "transport_barrier",
    "current_profile",
    "global_equilibrium",
    "plasma_wall",
)

# ── 16-layer plasma hierarchy (refined decomposition) ─────────────────

PLASMA_LAYER_NAMES_16: tuple[str, ...] = (
    "micro_turbulence_itg",
    "micro_turbulence_tem",
    "zonal_flow_shear",
    "geodesic_acoustic_mode",
    "mhd_tearing_islands",
    "mhd_resistive_wall",
    "sawtooth_reconnection",
    "elm_peeling_ballooning",
    "transport_barrier_pedestal",
    "transport_barrier_itb",
    "current_profile_ohmic",
    "current_profile_bootstrap",
    "global_equilibrium_gs",
    "global_equilibrium_shape",
    "plasma_wall_sputtering",
    "plasma_wall_recycling",
)

SUPPORTED_PLASMA_LAYER_COUNTS: frozenset[int] = frozenset(
    {*range(1, len(PLASMA_LAYER_NAMES) + 1), len(PLASMA_LAYER_NAMES_16)}
)

# Natural frequencies [rad/s] — illustrative order-of-magnitude labels.
# They are not fitted to a named diagnostic campaign or reactor scenario.
#
# P0 micro:  ~100 kHz drift-wave → ω ~ 6.28e5 (normalised below)
# P1 zonal:  ~1 kHz GAM frequency → ω ~ 6.28e3
# P2 MHD:    ~1 kHz Mirnov (rotating NTM 2/1) → ω ~ 6.28e3
# P3 saw/ELM: ~10–100 Hz sawtooth/ELM → ω ~ 62.8–628
# P4 barrier: ~10 Hz pedestal rebuild → ω ~ 62.8
# P5 current: ~0.1 Hz resistive diffusion → ω ~ 0.628
# P6 equil:   ~0.1 Hz equilibrium evolution → ω ~ 0.628
# P7 PWI:     ~0.01 Hz wall recycling → ω ~ 0.063
#
# Log-normalised to [0.1, 10.0] for numerical stability in the
# Kuramoto integrator (absolute timescale is handled by dt).
OMEGA_PLASMA_8 = np.array(
    [
        8.50,  # P0: micro-turbulence (fastest)
        5.20,  # P1: zonal flows
        4.80,  # P2: MHD / tearing modes
        3.10,  # P3: sawtooth / ELM cycles
        2.40,  # P4: transport barrier dynamics
        0.85,  # P5: current profile evolution
        0.72,  # P6: global equilibrium
        0.18,  # P7: plasma-wall interaction (slowest)
    ],
    dtype=np.float64,
)

# ── 16-layer plasma natural frequencies (refined) ──────────────────

OMEGA_PLASMA_16 = np.array(
    [
        9.20,  # micro_turbulence_itg
        8.80,  # micro_turbulence_tem
        5.80,  # zonal_flow_shear
        5.40,  # geodesic_acoustic_mode (GAM)
        5.00,  # mhd_tearing_islands
        4.60,  # mhd_resistive_wall
        3.40,  # sawtooth_reconnection
        2.80,  # elm_peeling_ballooning
        2.50,  # transport_barrier_pedestal
        2.20,  # transport_barrier_itb
        0.95,  # current_profile_ohmic
        0.75,  # current_profile_bootstrap
        0.70,  # global_equilibrium_gs
        0.65,  # global_equilibrium_shape
        0.22,  # plasma_wall_sputtering
        0.12,  # plasma_wall_recycling
    ],
    dtype=np.float64,
)


# ── Calibration constants ───────────────────────────────────────────
# Dimensionless plasma-coupling calibration coefficients, named here so the
# physics scaling is auditable rather than buried in magic literals. They are
# model tuning parameters, not values imported from external literature.
_PLASMA_DECAY_ALPHA = 0.5  # exponential distance-decay rate across the timescale gap (steeper than Paper 27)
_PLASMA_BASE_COUPLING = 0.30  # baseline inter-layer coupling K_base before beta scaling
_BETA_COUPLING_GAIN = 0.5  # sensitivity of K_base to the normalised beta proxy
_BETA_PROXY_CLIP_MAX = 2.0  # upper bound applied to the beta proxy before scaling
_Q_CYL_COEFFICIENT = 5.0  # coefficient in the cylindrical safety factor q_cyl = 5 a^2 B0 / (R0 Ip)


# ── Coupling matrix builders ────────────────────────────────────────


def _base_plasma_knm(L: int = 8, K_base: float = 0.30) -> NDArray[np.float64]:
    """Distance-decay baseline with plasma-specific physics overlays.

    Uses weaker exponential decay (α=0.5) than Paper 27 because plasma
    layers span wider timescale separation.
    """
    idx = np.arange(L)
    dist = np.abs(idx[:, None] - idx[None, :])
    K = K_base * np.exp(-_PLASMA_DECAY_ALPHA * dist)
    return np.asarray(K, dtype=np.float64)


def _apply_physics_couplings(K: NDArray[np.float64]) -> None:
    """Overlay literature-motivated example couplings.

    The constants are hand-selected model parameters. They have not been
    calibrated against DIII-D, JET, or another named reactor campaign.
    """
    L = K.shape[0]
    if L < 8:
        return

    # Scale indices for L=16 if needed
    s = L // 8

    # Diamond et al. 2005: drift-wave / zonal-flow predator–prey
    K[0 * s, 1 * s] = K[1 * s, 0 * s] = 0.42

    # Terry 2000: E×B shear suppression of turbulent transport
    K[1 * s, 4 * s] = K[4 * s, 1 * s] = 0.28

    # La Haye 2006: NTM ↔ bootstrap current (q-profile flattening)
    K[2 * s, 5 * s] = K[5 * s, 2 * s] = 0.35

    # Porcelli 1996: sawtooth ↔ current redistribution
    K[3 * s, 5 * s] = K[5 * s, 3 * s] = 0.30

    # Sawtooth/ELM ↔ transport barrier (ELM crash depletes pedestal)
    K[3 * s, 4 * s] = K[4 * s, 3 * s] = 0.32

    # Transport–equilibrium: pressure ↔ GS reconstruction
    K[4 * s, 6 * s] = K[6 * s, 4 * s] = 0.25

    # PWI ↔ edge transport (recycling, impurity influx)
    K[7 * s, 4 * s] = K[4 * s, 7 * s] = 0.20

    # PWI ↔ equilibrium (wall conditioning affects global)
    K[7 * s, 6 * s] = K[6 * s, 7 * s] = 0.15


def _apply_mode_bias(K: NDArray[np.float64], mode: str) -> None:
    """Amplify couplings for a specific instability scenario.

    Only the eight- and sixteen-layer hierarchies are biased; for ``L < 8`` the
    matrix is returned unchanged whatever the mode.
    """
    L = K.shape[0]
    if L < 8:
        return

    s = L // 8

    if mode == "elm":
        # Enhanced sawtooth/ELM ↔ transport barrier interaction
        K[3 * s, 4 * s] *= 1.8
        K[4 * s, 3 * s] *= 1.8
        # ELM crashes couple to PWI (wall heat load)
        K[3 * s, 7 * s] = max(K[3 * s, 7 * s], 0.22)
        K[7 * s, 3 * s] = max(K[7 * s, 3 * s], 0.22)

    elif mode == "ntm":
        # Enhanced NTM ↔ current profile coupling
        K[2 * s, 5 * s] *= 1.6
        K[5 * s, 2 * s] *= 1.6
        # NTM couples to transport barrier (island flattens gradient)
        K[2 * s, 4 * s] = max(K[2 * s, 4 * s], 0.25)
        K[4 * s, 2 * s] = max(K[4 * s, 2 * s], 0.25)

    elif mode == "sawtooth":
        # Enhanced sawtooth ↔ current coupling
        K[3 * s, 5 * s] *= 1.7
        K[5 * s, 3 * s] *= 1.7
        # Sawtooth modulates core turbulence
        K[3 * s, 0 * s] = max(K[3 * s, 0 * s], 0.18)
        K[0 * s, 3 * s] = max(K[0 * s, 3 * s], 0.18)

    elif mode == "hybrid":
        # Advanced scenario: all couplings slightly elevated
        K *= 1.15


_VALID_MODES = frozenset({"baseline", "elm", "ntm", "sawtooth", "hybrid"})


def _validate_plasma_layer_count(L: int) -> None:
    """Require a layer count with a defined built-in plasma ontology."""
    if isinstance(L, bool) or not isinstance(L, int) or L <= 0:
        raise ValueError("L must be a positive integer")
    if L not in SUPPORTED_PLASMA_LAYER_COUNTS:
        raise ValueError("L must be in 1..8 or equal to 16 for the built-in plasma hierarchy")


def _require_positive_finite(name: str, value: float) -> None:
    """Validate positive finite plasma parameters."""
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be positive and finite")


def _validate_build_inputs(
    *,
    L: int,
    K_base: float,
    zeta_uniform: float,
    custom_overrides: dict[tuple[int, int], float] | None,
    layer_names: Sequence[str] | None,
) -> None:
    """Validate plasma K_nm builder inputs before matrix construction."""
    _validate_plasma_layer_count(L)
    if not np.isfinite(K_base) or K_base < 0.0:
        raise ValueError("K_base must be finite and non-negative")
    if not np.isfinite(zeta_uniform) or zeta_uniform < 0.0:
        raise ValueError("zeta_uniform must be finite and non-negative")
    if layer_names is not None:
        if len(layer_names) != L:
            raise ValueError("layer_names length must match L")
        if any(not isinstance(name, str) or not name or name.strip() != name for name in layer_names):
            raise ValueError("layer_names must contain non-empty, trimmed strings")
        if len(set(layer_names)) != L:
            raise ValueError("layer_names must be unique")

    if custom_overrides is None:
        return
    for (i, j), val in custom_overrides.items():
        if not (0 <= i < L and 0 <= j < L):
            raise IndexError(f"Override index ({i}, {j}) out of range for L={L}")
        if not np.isfinite(val) or val < 0.0:
            raise ValueError("custom_overrides values must be finite and non-negative")


def build_knm_plasma(
    mode: str = "baseline",
    L: int = 8,
    K_base: float = 0.30,
    zeta_uniform: float = 0.0,
    custom_overrides: dict[tuple[int, int], float] | None = None,
    layer_names: Sequence[str] | None = None,
) -> KnmSpec:
    """Build a plasma-labelled example Knm coupling matrix.

    Parameters
    ----------
    mode : str
        Instability scenario bias.  One of: baseline, elm, ntm,
        sawtooth, hybrid. The bias applies only for ``L`` of 8 or 16; for
        ``L`` from 1 to 7 every mode gives the baseline matrix.
    L : int
        Number of plasma layers. The built-in ontology supports ordered
        prefixes from 1 through 8 and the explicit 16-layer refinement.
    K_base : float
        Base coupling strength for exponential decay backbone.
    zeta_uniform : float
        Global driver gain ζ applied uniformly to all layers.
    custom_overrides : dict, optional
        Explicit (i, j) → value overrides applied last.
        Automatically symmetrised.
    layer_names : sequence of str, optional
        Display aliases for the selected positional ontology. They do not
        remap coupling indices. Defaults to ``PLASMA_LAYER_NAMES[:L]`` for
        reduced 1-8 layer models or ``PLASMA_LAYER_NAMES_16`` for ``L=16``.

    Returns
    -------
    KnmSpec
        Ready for UPDESystem consumption.
    """
    if mode not in _VALID_MODES:
        raise ValueError(f"Unknown plasma mode {mode!r}; choose from {sorted(_VALID_MODES)}")
    _validate_build_inputs(
        L=L,
        K_base=K_base,
        zeta_uniform=zeta_uniform,
        custom_overrides=custom_overrides,
        layer_names=layer_names,
    )

    K = _base_plasma_knm(L, K_base)
    _apply_physics_couplings(K)

    if mode != "baseline":
        _apply_mode_bias(K, mode)

    if custom_overrides:
        for (i, j), val in custom_overrides.items():
            K[i, j] = val
            K[j, i] = val

    # Symmetry guarantee
    K = 0.5 * (K + K.T)
    np.maximum(K, 0.0, out=K)

    zeta = np.full(L, zeta_uniform, dtype=np.float64) if zeta_uniform != 0.0 else None

    if layer_names:
        names = list(layer_names)
    elif L == 16:
        names = list(PLASMA_LAYER_NAMES_16)
    else:
        names = list(PLASMA_LAYER_NAMES[:L])

    return KnmSpec(K=K, zeta=zeta, layer_names=names)


def plasma_omega(L: int = 8) -> NDArray[np.float64]:
    """Return illustrative natural frequencies for a supported hierarchy.

    For ``L=1..8``, return the matching ordered prefix of
    ``OMEGA_PLASMA_8``. For ``L=16``, return ``OMEGA_PLASMA_16``. Other
    counts are rejected because no built-in plasma ontology defines them.
    """
    _validate_plasma_layer_count(L)
    if L <= 8:
        return OMEGA_PLASMA_8[:L].copy()
    return OMEGA_PLASMA_16.copy()


def build_knm_plasma_from_config(
    R0: float,
    a: float,
    B0: float,
    Ip: float,
    n_e: float,
    *,
    mode: str = "baseline",
    L: int = 8,
    zeta_uniform: float = 0.0,
) -> KnmSpec:
    """Build plasma Knm with coupling strengths scaled by machine parameters.

    Adjusts K_base via the normalised beta proxy:

        K_base = 0.30 · (1 + 0.5 · β_proxy)

    where β_proxy = n_e [1e19] · a / B0^2 is a dimensionless pressure
    proxy.  Higher β means stronger multi-scale coupling because more
    free energy drives instabilities.

    Parameters
    ----------
    R0 : float  Major radius [m]
    a  : float  Minor radius [m]
    B0 : float  Toroidal field [T]
    Ip : float  Plasma current [MA]
    n_e : float  Line-averaged density [1e19 m^-3]
    mode, L, zeta_uniform : same as build_knm_plasma
    """
    _require_positive_finite("R0", R0)
    _require_positive_finite("a", a)
    _require_positive_finite("B0", B0)
    _require_positive_finite("Ip", Ip)
    _require_positive_finite("n_e", n_e)

    # β_proxy ~ p / (B^2/2μ0) ∝ n·T / B^2; T ∝ a·B via confinement
    beta_proxy = n_e * a / B0**2
    K_base = _PLASMA_BASE_COUPLING * (1.0 + _BETA_COUPLING_GAIN * np.clip(beta_proxy, 0.0, _BETA_PROXY_CLIP_MAX))

    # q_cyl ≈ 5 a² B0 / (R0 Ip) — used to detect low-q (sawtooth-prone)
    q_cyl = _Q_CYL_COEFFICIENT * a**2 * B0 / (R0 * Ip)

    auto_mode = mode
    if mode == "baseline" and q_cyl < 1.0:
        auto_mode = "sawtooth"

    return build_knm_plasma(
        mode=auto_mode,
        L=L,
        K_base=K_base,
        zeta_uniform=zeta_uniform,
    )
