# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — CI runner hardening policy tests
"""Every CI job records its runner's network egress before anything else runs.

Each job that runs steps starts with ``step-security/harden-runner`` in audit
mode, pinned to one full commit hash across all workflows. Jobs that call a
reusable workflow have no steps of their own; the called jobs carry the step.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
_WORKFLOWS = sorted((ROOT / ".github/workflows").glob("*.yml"))
_HARDEN = re.compile(r"^step-security/harden-runner@[0-9a-f]{40}$")


def _jobs(path: Path) -> dict[str, Any]:
    """Return the jobs of one workflow, with every scalar kept as a string."""
    payload = yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    assert isinstance(payload, dict)
    jobs = payload["jobs"]
    assert isinstance(jobs, dict)
    return jobs


def _first_steps() -> list[tuple[str, dict[str, Any]]]:
    """Return the first step of every job that has steps, labelled workflow:job."""
    return [
        (f"{path.name}:{name}", job["steps"][0])
        for path in _WORKFLOWS
        for name, job in _jobs(path).items()
        if "steps" in job
    ]


def test_every_workflow_is_covered() -> None:
    """The policy reads every workflow file and finds jobs with steps in each."""
    assert len(_WORKFLOWS) >= 20
    labelled = {label.split(":")[0] for label, _ in _first_steps()}
    assert labelled == {path.name for path in _WORKFLOWS}


@pytest.mark.parametrize(("label", "step"), _first_steps(), ids=lambda value: value if isinstance(value, str) else "")
def test_first_step_hardens_the_runner_in_audit_mode(label: str, step: dict[str, Any]) -> None:
    """The first step of the job is the pinned harden-runner in audit mode."""
    assert _HARDEN.match(step.get("uses", "")), label
    assert step["with"] == {"egress-policy": "audit"}, label


def test_one_harden_runner_pin_across_all_workflows() -> None:
    """All jobs use the same harden-runner commit, so a bump moves every job together."""
    assert len({step["uses"] for _, step in _first_steps()}) == 1
