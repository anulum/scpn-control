# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Ownership years of the benchmark reports.

"""Every benchmark command writes the year of its run into the header of its report."""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("script", "options"),
    [
        ("bench_aer_observation.py", ["--iterations", "2", "--json-out", "report.json", "--md-out"]),
        ("bench_capacitor_bank_energy.py", ["--steps", "2", "--discharge-steps", "2", "--markdown-out"]),
        ("bench_multi_shot_campaign.py", ["--steps", "2", "--md-out"]),
        ("bench_pulsed_mpc_adapter.py", ["--steps", "2", "--md-out"]),
        ("bench_pulsed_scenario_scheduler.py", ["--iterations", "2", "--skip-rust", "--md-out"]),
        ("bench_runtime_admission.py", ["--iterations", "2", "--md-out"]),
    ],
)
def test_a_report_states_the_year_of_its_run(tmp_path: Path, script: str, options: list[str]) -> None:
    """Run the command itself; an empty PATH keeps it from building the Rust counterpart.

    Parameters
    ----------
    tmp_path : Path
        Working directory of the command and place of its reports.
    script : str
        Command below ``benchmarks``.
    options : list[str]
        A short run; the last option takes the path of the Markdown report.
    """
    report = tmp_path / "report.md"
    started = datetime.now(UTC).year
    subprocess.run(
        [sys.executable, str(ROOT / "benchmarks" / script), "--warmup", "1", *options, str(report)],
        cwd=tmp_path,
        env={**os.environ, "PATH": "", "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT)])},
        check=True,
        capture_output=True,
        timeout=120,
    )
    ended = datetime.now(UTC).year

    header = report.read_text(encoding="utf-8").splitlines()[2:4]
    assert header in [
        [
            f"<!-- © Concepts 1996–{year} Miroslav Šotek. All rights reserved. -->",
            f"<!-- © Code 2020–{year} Miroslav Šotek. All rights reserved. -->",
        ]
        for year in (started, ended)
    ]
