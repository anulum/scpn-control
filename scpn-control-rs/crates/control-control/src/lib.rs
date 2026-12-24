// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Control — Rust control-kernel module registry.

//! Control systems modules.
//!
//! Stage 7: PID, optimal, MPC, SNN, digital twin, SPI, SOC-learning, analytic.

#![deny(missing_docs, rustdoc::broken_intra_doc_links)]

/// Analytic Shafranov equilibrium.
pub mod analytic;
/// Capacitor-bank discharge with its energy ledger.
pub mod capacitor_bank;
/// Tokamak digital twin with a small neural controller.
pub mod digital_twin;
/// Robust H-infinity control.
pub mod h_infinity;
/// Model predictive control of the plasma shape.
pub mod mpc;
/// Campaigns of pulsed shots with their admission records.
pub mod multi_shot_campaign;
/// Multi-coil optimal control by singular value decomposition.
pub mod optimal;
/// Position control with proportional, integral and derivative terms.
pub mod pid;
/// Deterministic pulsed-shot lifecycle scheduler and admission guards.
pub mod pulsed_scenario;
/// Spiking neural controllers.
pub mod snn;
/// Learning control of self-organised critical transport.
pub mod soc_learning;
/// Disruption mitigation by shattered pellet injection.
pub mod spi;

/// Lowercase hex-encode a byte slice (e.g. a SHA-256 digest).
///
/// `digest` 0.11 returns an array type that no longer implements `LowerHex`,
/// so digests are encoded explicitly; the output is byte-identical to the
/// previous `format!("{:x}", finalize())`.
pub fn to_hex(bytes: &[u8]) -> String {
    use core::fmt::Write as _;
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// Gregorian year in UTC of a time in seconds since 1970-01-01T00:00:00Z.
///
/// The benchmark reports state it as the end year of their ownership lines.
pub fn utc_year(unix_seconds: u64) -> u64 {
    let mut days = unix_seconds / 86_400;
    // The calendar repeats after 400 years, which are 146,097 days.
    let mut year = 1970 + days / 146_097 * 400;
    days %= 146_097;
    loop {
        let leap =
            year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400));
        let length = if leap { 366 } else { 365 };
        if days < length {
            return year;
        }
        days -= length;
        year += 1;
    }
}
