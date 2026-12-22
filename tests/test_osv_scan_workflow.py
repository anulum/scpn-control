# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — OSV scan workflow policy tests
"""Every lock file is scanned for known vulnerabilities on each change and weekly.

The OSV scan workflow installs the osv-scanner release binary only after its
SHA-256 matches the published digest, then scans every tracked lock and
requirements file. These tests pin the triggers, the permissions, the verified
binary and the coverage of the scan, so that a new lock file cannot escape it.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
_PINNED = re.compile(r"^[^@\s]+@[0-9a-f]{40}$")
_LOCK_NAMES = re.compile(
    r"(^|/)(requirements[^/]*\.txt|requirements/[^/]+\.txt|Cargo\.lock|pnpm-lock\.yaml|package-lock\.json|"
    r"yarn\.lock|uv\.lock|poetry\.lock|Pipfile\.lock|go\.sum|Gemfile\.lock|composer\.lock)$"
)


def _workflow() -> dict[str, Any]:
    """Load the workflow with every scalar kept as a string, so `on` stays a key."""
    text = (ROOT / ".github/workflows/osv-scan.yml").read_text(encoding="utf-8")
    payload = yaml.load(text, Loader=yaml.BaseLoader)
    assert isinstance(payload, dict)
    return payload


def _steps() -> list[dict[str, Any]]:
    """Return the steps of the single scan job."""
    (job,) = _workflow()["jobs"].values()
    steps = job["steps"]
    assert isinstance(steps, list)
    return steps


def _git_files(*patterns: str) -> set[str]:
    """Return the tracked files that match the given pathspecs (all files when none are given)."""
    git = shutil.which("git")
    assert git is not None
    listed = subprocess.run(
        [git, "ls-files", "-z", "--", *patterns], cwd=ROOT, capture_output=True, check=True
    ).stdout.decode("utf-8")
    return {name for name in listed.split("\0") if name}


def test_scans_on_change_weekly_and_on_demand() -> None:
    """Pushes and pull requests to main, a weekly schedule and manual dispatch all run the scan."""
    triggers = _workflow()["on"]
    assert triggers["push"] == {"branches": ["main"]}
    assert triggers["pull_request"] == {"branches": ["main"]}
    assert len(triggers["schedule"]) == 1
    assert "workflow_dispatch" in triggers


def test_permissions_are_read_only_and_actions_pinned() -> None:
    """No scope at workflow level, contents read for the job, hash-pinned actions, egress recorded first."""
    workflow = _workflow()
    assert workflow["permissions"] == {}
    (job,) = workflow["jobs"].values()
    assert job["permissions"] == {"contents": "read"}
    steps = _steps()
    assert all(_PINNED.match(step["uses"]) for step in steps if "uses" in step)
    assert steps[0]["uses"].startswith("step-security/harden-runner@")


def test_scanner_binary_is_checked_against_the_published_digest() -> None:
    """The release binary is used only after a strict SHA-256 check against the pinned digest."""
    (install,) = [step for step in _steps() if step.get("name") == "Install the verified osv-scanner release binary"]
    assert install["env"] == {
        "OSV_SCANNER_VERSION": "2.7.1",
        "OSV_SCANNER_SHA256": "fb7dab19a8bd9bbe5c3189f09d4b7ee1820c9553a23bac202648a56efd2f6ee8",
    }
    assert "sha256sum --check --strict" in install["run"]
    assert "--proto '=https'" in install["run"]


def test_every_tracked_lock_file_is_scanned() -> None:
    """The pathspecs of the scan step select exactly the tracked lock and requirements files."""
    (scan,) = [step for step in _steps() if step.get("name") == "Scan every lock and requirements file"]
    match = re.search(r"git ls-files -z -- (.+?)\)", scan["run"])
    assert match is not None
    patterns = re.findall(r"'([^']+)'", match.group(1))
    scanned = _git_files(*patterns)
    lock_files = {path for path in _git_files() if _LOCK_NAMES.search(path)}
    assert scanned == lock_files
    assert "scan source --config osv-scanner.toml" in scan["run"]
    assert "requirements-dev.txt" in scanned


def test_dev_requirements_carry_the_security_floors() -> None:
    """The development requirements raise two transitive packages above their advisories."""
    lines = (ROOT / "requirements-dev.txt").read_text(encoding="utf-8").splitlines()
    assert "filelock>=4.3.0" in lines
    assert "virtualenv>=21.14.10" in lines
