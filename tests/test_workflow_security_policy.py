# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Workflow security policy tests.

"""Workflow security invariants that hold without the workflow linters installed.

The static-governance job runs ``actionlint`` and ``zizmor`` on every push. These
tests pin the properties those audits found and the wiring of the audits
themselves, so a regression fails in every test shard as well:

- every checkout drops its credentials once the repository is on disk;
- no ``run`` block expands an event field or a workflow input inline, where a
  crafted value would become shell code;
- the two workflow linters run, actionlint from a release binary verified against
  a pinned SHA-256 and zizmor from the hash-locked lint requirements.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
_INLINE_EXPANSION = re.compile(r"\$\{\{\s*(github\.event\.|inputs\.)")


def _steps(path: Path) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield ``(job name, step)`` for every step of every job in a workflow."""
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(document, dict), path.name
    jobs = document.get("jobs", {})
    assert isinstance(jobs, dict), path.name
    for name, job in jobs.items():
        for step in job.get("steps", []) if isinstance(job, dict) else []:
            assert isinstance(step, dict), f"{path.name}:{name}"
            yield str(name), step


def test_every_checkout_drops_its_credentials() -> None:
    """No job keeps the checkout token in the repository's Git configuration."""
    checked = 0
    for path in WORKFLOWS:
        for job, step in _steps(path):
            if str(step.get("uses", "")).startswith("actions/checkout@"):
                checked += 1
                assert step.get("with", {}).get("persist-credentials") is False, f"{path.name}:{job}"
    assert checked >= 40


def test_no_run_block_expands_an_event_field_or_input_inline() -> None:
    """Event fields and inputs reach shell code only through the environment."""
    checked = 0
    for path in WORKFLOWS:
        for job, step in _steps(path):
            script = step.get("run")
            if isinstance(script, str):
                checked += 1
                assert _INLINE_EXPANSION.search(script) is None, f"{path.name}:{job}:{step.get('name')}"
    assert checked >= 100


def test_every_job_has_a_time_limit() -> None:
    """GitHub ends a hanging job only after six hours; a limit is generous, not tight."""
    limits = {
        f"{path.name}:{name}": job.get("timeout-minutes")
        for path in WORKFLOWS
        for name, job in yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"].items()
        if "uses" not in job
    }
    assert len(limits) >= 50
    assert [name for name, limit in limits.items() if not isinstance(limit, int)] == []


def test_static_governance_runs_both_workflow_linters_from_pinned_sources() -> None:
    """The actionlint binary is checksum-verified before it runs; zizmor is hash-locked and fails on medium."""
    path = ROOT / ".github" / "workflows" / "ci-static-governance.yml"
    steps = {str(step.get("name")): step for job, step in _steps(path) if job == "python-lint"}
    lint = steps["Workflow lint (actionlint)"]
    assert re.fullmatch(r"[0-9a-f]{64}", lint["env"]["ACTIONLINT_SHA256"])
    assert re.fullmatch(r"\d+\.\d+\.\d+", lint["env"]["ACTIONLINT_VERSION"])
    script = lint["run"]
    assert script.index("sha256sum -c -") < script.index('"$RUNNER_TEMP/actionlint" -color')
    audit = steps["Workflow security audit (zizmor)"]
    assert audit["run"] == "zizmor --offline --min-severity medium .github/workflows"
    lock = (ROOT / "requirements" / "ci-lint.txt").read_text(encoding="utf-8")
    assert re.search(r"^zizmor==\d+\.\d+\.\d+ \\\n    --hash=sha256:[0-9a-f]{64}", lock, re.MULTILINE)
    names = list(steps)
    assert names.index("Install lint and policy dependencies") < names.index("Workflow security audit (zizmor)")
