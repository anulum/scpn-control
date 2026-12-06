# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — CLI benchmark command tests
"""Tests for the ``benchmark`` CLI command (PID vs SNN per-step timing)."""

from __future__ import annotations

import json

import pytest
from click.testing import CliRunner

from scpn_control.cli import main


@pytest.fixture
def runner() -> CliRunner:
    """Return a Click test runner for invoking the CLI in process."""
    return CliRunner()


def test_benchmark_json_out(runner: CliRunner) -> None:
    """The JSON report carries the iteration count and positive per-step timings."""
    result = runner.invoke(main, ["benchmark", "--n-bench", "100", "--json-out"])
    assert result.exit_code == 0
    data = json.loads(result.output)
    for key in ("n_bench", "pid_us_per_step", "snn_us_per_step", "speedup_ratio"):
        assert key in data
    assert data["n_bench"] == 100
    assert data["pid_us_per_step"] > 0


def test_benchmark_text_output(runner: CliRunner) -> None:
    """The text report names the PID, SNN and ratio lines."""
    result = runner.invoke(main, ["benchmark", "--n-bench", "50"])
    assert result.exit_code == 0
    assert "PID:" in result.output
    assert "SNN:" in result.output
    assert "Ratio:" in result.output


def test_benchmark_refuses_zero_iterations_before_work(runner: CliRunner) -> None:
    """``--n-bench 0`` is a usage error; it used to crash in ``statistics.mean`` on an empty sample."""
    result = runner.invoke(main, ["benchmark", "--n-bench", "0", "--n-warmup", "0", "--json-out"])
    assert result.exit_code == 2
    assert "Invalid value" in result.output
    assert "1<=x<=10000000" in result.output


def test_benchmark_with_one_iteration_reports_that_sample_as_every_percentile(runner: CliRunner) -> None:
    """The smallest admitted sample gives nearest-rank p95 and p99 from its only value."""
    result = runner.invoke(main, ["benchmark", "--n-bench", "1", "--n-warmup", "0", "--json-out"])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert data["n_bench"] == 1
    assert data["pid_p95_us"] == data["pid_p99_us"] == data["pid_p50_us"]
    assert data["snn_p95_us"] == data["snn_p99_us"] == data["snn_p50_us"]
