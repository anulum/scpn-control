# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Dependency review workflow policy tests
"""Every pull request to main has its dependency changes reviewed.

The dependency review workflow fails a pull request that adds a dependency
with a known vulnerability of any severity. It runs with read-only
permissions, records the runner's network egress, and uses actions pinned to
full commit hashes.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
_PINNED = re.compile(r"^[^@\s]+@[0-9a-f]{40}$")


def _workflow() -> dict[str, Any]:
    """Load the workflow with every scalar kept as a string, so `on` stays a key."""
    text = (ROOT / ".github/workflows/dependency-review.yml").read_text(encoding="utf-8")
    payload = yaml.load(text, Loader=yaml.BaseLoader)
    assert isinstance(payload, dict)
    return payload


def _steps() -> list[dict[str, Any]]:
    """Return the steps of the single review job."""
    (job,) = _workflow()["jobs"].values()
    steps = job["steps"]
    assert isinstance(steps, list)
    return steps


def test_runs_on_every_pull_request_to_main_only() -> None:
    """The workflow triggers on pull requests to main and on nothing else."""
    assert _workflow()["on"] == {"pull_request": {"branches": ["main"]}}


def test_permissions_are_read_only() -> None:
    """No token scope is granted at workflow level; the job reads contents only."""
    workflow = _workflow()
    assert workflow["permissions"] == {}
    (job,) = workflow["jobs"].values()
    assert job["permissions"] == {"contents": "read"}


def test_every_action_is_pinned_and_the_runner_is_hardened_first() -> None:
    """All actions are pinned to a commit hash; egress is recorded before anything runs."""
    steps = _steps()
    assert all(_PINNED.match(step["uses"]) for step in steps if "uses" in step)
    assert steps[0]["uses"].startswith("step-security/harden-runner@")
    assert steps[0]["with"] == {"egress-policy": "audit"}


def test_review_fails_on_any_known_vulnerability() -> None:
    """The review fails at the lowest severity and does not need write access to comment."""
    (review,) = [step for step in _steps() if step.get("uses", "").startswith("actions/dependency-review-action@")]
    assert review["with"] == {"fail-on-severity": "low", "comment-summary-in-pr": "never"}
