# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Rust Engine Optional Native-Call Tests
"""Optional native method calls never fail the engine.

``_call_optional`` retries a keyword call positionally in the PyO3 argument
order, and returns ``None`` with a debug record when the retry or the call
itself fails, so an optional telemetry or shutdown hook cannot abort a run.
"""

from __future__ import annotations

import logging

import pytest

from scpn_control.core.rust_engine import NeuroCyberneticEngine


class _PositionalOnlyTransport:
    """A native object whose transport setter takes positional arguments only and then fails."""

    def __init__(self) -> None:
        """Start with no recorded calls."""
        self.positional_calls: list[tuple[object, ...]] = []

    def set_transport_settings(self, *args: object) -> None:
        """Record a positional call, then fail as a broken backend would."""
        self.positional_calls.append(args)
        raise RuntimeError("socket closed")


class _FailingTelemetry:
    """A native object whose telemetry hook fails with a non-signature error."""

    def extract_slab_telemetry(self) -> dict[str, object]:
        """Fail as a backend without telemetry would."""
        raise ValueError("telemetry unavailable")


def test_failed_positional_retry_returns_none(caplog: pytest.LogCaptureFixture) -> None:
    """A keyword call rejected by signature is retried positionally; a failing retry returns None."""
    engine = NeuroCyberneticEngine(n_neurons=8, seed=3)
    target = _PositionalOnlyTransport()

    with caplog.at_level(logging.DEBUG, logger="SCPN.Control.RustEngine"):
        result = engine._call_optional(target, "set_transport_settings", port=5555, endpoint="239.0.0.1")

    assert result is None
    assert target.positional_calls == [("239.0.0.1", 5555)]
    assert "native optional method fallback for set_transport_settings failed: socket closed" in caplog.text


def test_failing_optional_call_returns_none(caplog: pytest.LogCaptureFixture) -> None:
    """A call that fails for any other reason returns None instead of raising."""
    engine = NeuroCyberneticEngine(n_neurons=8, seed=3)

    with caplog.at_level(logging.DEBUG, logger="SCPN.Control.RustEngine"):
        result = engine._call_optional(_FailingTelemetry(), "extract_slab_telemetry")

    assert result is None
    assert "native optional method extract_slab_telemetry() failed without hard-fail: telemetry unavailable" in (
        caplog.text
    )
