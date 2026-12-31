# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Blocking dependency lock audit workflow contracts.

"""Bind every committed dependency lock to a required CI audit without open-ended filters.

An ignored Python advisory needs its own comment paragraph with a review-by
date, and the suite fails once that date has passed.
"""

from __future__ import annotations

import datetime as dt
import re
import subprocess
import tomllib
from pathlib import Path
from typing import Any, cast

import pytest
import yaml

from tools.ci_workflow_inventory import REPOSITORY_ROOT, load_ci_workflow_policy, workflow_path_for_job

_IGNORED = re.compile(r"--ignore-vuln\s+(\S+)")
_REVIEW_BY = re.compile(r"[Rr]eview\s+by\s*(?:\n\s*#\s*)?(\d{4}-\d{2}-\d{2})")


def review_dates(text: str) -> dict[str, dt.date]:
    """Return the review-by date of each advisory a workflow text ignores.

    Every exception has its own comment paragraph, which names its IDs and gives
    one date; an empty comment line or any other line ends a paragraph. An ID
    without such a paragraph is missing from the result.
    """
    paragraphs: list[list[str]] = [[]]
    for line in text.splitlines():
        words = line.strip()
        if words.startswith("#") and words.strip("# "):
            paragraphs[-1].append(words)
        else:
            paragraphs.append([])
    found: dict[str, dt.date] = {}
    ignored = set(_IGNORED.findall(text))
    for paragraph in ("\n".join(lines) for lines in paragraphs):
        dates = [dt.date.fromisoformat(day) for day in _REVIEW_BY.findall(paragraph)]
        if len(dates) == 1:
            named = ignored & set(re.findall(r"[A-Za-z0-9-]+", paragraph))
            found.update(dict.fromkeys(named, dates[0]))
    return found


def _python_audit_text() -> str:
    """Return the text of the workflow that runs ``pip-audit``."""
    return workflow_path_for_job("python-audit").read_text(encoding="utf-8")


def _workflow(path: Path) -> dict[str, Any]:
    """Read a physical workflow through the maintained distributed inventory."""
    return cast(dict[str, Any], yaml.safe_load(path.read_text(encoding="utf-8")))


def test_audit_jobs_are_unconditional_and_reach_the_required_gate() -> None:
    """Keep all audit failures inside the required security category result."""
    policy = load_ci_workflow_policy()
    category = next(item for item in policy["categories"] if item["id"] == "security-supply-chain")
    coordinator = _workflow(REPOSITORY_ROOT / policy["coordinator"])
    gate = coordinator["jobs"][policy["required_gate"]]
    caller = coordinator["jobs"][category["id"]]
    assert category["id"] in gate["needs"]
    assert gate["if"] == "always()"
    assert caller == {"uses": "./" + category["workflow"]}
    workflow = _workflow(REPOSITORY_ROOT / category["workflow"])
    for name in ("python-audit", "studio-web-audit", "rust-audit"):
        assert name in category["jobs"] and name in policy["job_order"]
        job = workflow["jobs"][name]
        assert "if" not in job and "continue-on-error" not in job
        assert "shell" not in job.get("defaults", {}).get("run", {})
        for step in job["steps"]:
            assert "if" not in step and "continue-on-error" not in step and "shell" not in step


def test_python_audit_pins_universal_lock_export_and_strict_scan() -> None:
    """Audit all optional, Python-version and platform pins without re-resolution."""
    job = _workflow(workflow_path_for_job("python-audit"))["jobs"]["python-audit"]
    commands = {step["name"]: step["run"] for step in job["steps"] if "run" in step}
    assert commands["Run pip audit"] == "python -m pip_audit"
    assert commands["Audit every locked Python package version"] == (
        "set -euo pipefail\n"
        'audit_dir="$(mktemp -d "${RUNNER_TEMP}/python-lock-audit.XXXXXX")"\n'
        'python tools/export_dependency_audit_lock.py --output "${audit_dir}/pylock.toml"\n'
        "python -m pip_audit --locked --strict \\\n"
        '  --ignore-vuln CVE-2026-137940 --ignore-vuln GHSA-rr9w-vmjp-9cg9 "${audit_dir}"\n'
    )
    assert "pip install --require-hashes -r requirements/ci-audit.txt" in commands["Install project and audit tools"]


def test_every_ignored_python_advisory_is_dated_and_not_past_its_review() -> None:
    """Fail for an exception without its own date, and from the day after the date."""
    text = _python_audit_text()
    dates = review_dates(text)
    assert set(dates) == set(_IGNORED.findall(text))
    today = dt.datetime.now(dt.UTC).date()
    overdue = sorted(advisory for advisory, date in dates.items() if date < today)
    assert not overdue, f"the review-by date of {overdue} has passed: remove the exception or ask for a new grant"


def test_no_other_workflow_ignores_a_python_advisory() -> None:
    """Keep every ``pip-audit`` exception in the one step whose dates are checked."""
    holder = workflow_path_for_job("python-audit").name
    for path in sorted((REPOSITORY_ROOT / ".github/workflows").glob("*.yml")):
        if path.name != holder:
            assert "--ignore-vuln" not in path.read_text(encoding="utf-8"), path.name


def test_osv_scanner_suppresses_only_the_advisories_pip_audit_ignores() -> None:
    """Each entry has a reason and lapses no later than the review-by date."""
    config = tomllib.loads((REPOSITORY_ROOT / "osv-scanner.toml").read_text(encoding="utf-8"))
    assert set(config) <= {"IgnoredVulns"}
    dates = review_dates(_python_audit_text())
    for entry in config.get("IgnoredVulns", []):
        assert set(entry) == {"id", "ignoreUntil", "reason"}
        assert isinstance(entry["ignoreUntil"], dt.datetime) and entry["ignoreUntil"].tzinfo is not None
        assert entry["ignoreUntil"].date() <= dates[entry["id"]]
        assert "no fixed release" in entry["reason"]


_FLAGS = "- run: pip_audit --ignore-vuln CVE-1 --ignore-vuln CVE-2\n"


@pytest.mark.parametrize(
    ("comments", "expected"),
    [
        (
            "# Review by 2027-01-15: a, CVE-1.\n#\n# Review by 2027-01-05: b, CVE-2.\n",
            {"CVE-1": dt.date(2027, 1, 15), "CVE-2": dt.date(2027, 1, 5)},
        ),
        ("# review by\n# 2027-01-15: pkg, CVE-1.\n\n# other, CVE-2.\n", {"CVE-1": dt.date(2027, 1, 15)}),
        ("# review by 2027-01-15, review by 2027-01-05: CVE-1, CVE-2.\n", {}),
        ("# review by 2027-01-15: CVE-10 and XCVE-2.\n", {}),
    ],
    ids=["one-each", "second-undated", "two-dates", "longer-ids"],
)
def test_a_review_date_belongs_to_the_paragraph_that_names_the_advisory(
    comments: str, expected: dict[str, dt.date]
) -> None:
    """Only a paragraph with one date and the exact ID dates an exception."""
    assert review_dates(comments + _FLAGS) == expected


def test_frontend_audit_uses_matching_pinned_tools_and_the_entire_lock() -> None:
    """Retain a lock-only pnpm audit without severity, dependency or error filters.

    The audit runs through ``tools/pnpm_audit_gate.py``, which fails on every
    advisory except one named by an expiring, development-only exception.
    """
    audit = _workflow(workflow_path_for_job("studio-web-audit"))["jobs"]["studio-web-audit"]
    product = _workflow(workflow_path_for_job("studio-web"))["jobs"]["studio-web"]
    assert audit["defaults"] == {"run": {"working-directory": "studio-web"}}
    commands = {step["name"]: step["run"] for step in audit["steps"] if "run" in step}
    assert commands == {
        "Enable pnpm": (
            "npm ci --prefix .github/requirements/pnpm\n"
            'echo "$GITHUB_WORKSPACE/.github/requirements/pnpm/node_modules/.bin" >> "$GITHUB_PATH"\n'
        ),
        "Audit the committed frontend lock": (
            "python3 ../tools/pnpm_audit_gate.py --exceptions ../.github/npm-audit-exceptions.json ."
        ),
    }
    for forbidden in ("--audit-level", "--prod", "--ignore", "--omit"):
        assert forbidden not in commands["Audit the committed frontend lock"], forbidden
    for path in sorted((REPOSITORY_ROOT / ".github/workflows").glob("*.yml")):
        source = path.read_text(encoding="utf-8")
        assert "pnpm audit" not in source, f"{path.name} calls pnpm audit directly"
        assert "npm audit" not in source, f"{path.name} calls npm audit directly"
    audit_node = next(step for step in audit["steps"] if step.get("uses", "").startswith("actions/setup-node@"))
    product_node = next(step for step in product["steps"] if step.get("uses", "").startswith("actions/setup-node@"))
    assert audit_node == product_node


def test_rust_audit_checks_both_committed_locks_without_suppressions() -> None:
    """Check the fuzz lock as well as the workspace lock using the pinned auditor.

    Ignored advisories exist only as expiring, build-only owner grants that
    ``tools/rust_advisory_exceptions.py`` binds to both ignore lists.
    """
    job = _workflow(workflow_path_for_job("rust-audit"))["jobs"]["rust-audit"]
    assert job["defaults"] == {"run": {"working-directory": "scpn-control-rs"}}
    commands = {step["name"]: step["run"] for step in job["steps"] if "run" in step}
    assert commands == {
        "Install cargo-audit": "cargo install --locked cargo-audit --version 0.23.0",
        "Check the advisory exceptions": (
            "python3 ../tools/rust_advisory_exceptions.py"
            " --exceptions ../.github/rust-advisory-exceptions.json"
            " --deny deny.toml --audit-config .cargo/audit.toml"
            " --workspace . --workspace fuzz"
        ),
        "Audit": "cargo audit",
        "Audit the committed fuzz lock": "cargo audit --file fuzz/Cargo.lock",
    }


def test_committed_lock_inventory_requires_audit_ownership_for_every_lock() -> None:
    """Refuse a newly committed ecosystem lock until its audit ownership is added."""
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=REPOSITORY_ROOT).decode().split("\0")
    names = {"uv.lock", "Cargo.lock", "pnpm-lock.yaml", "package-lock.json", "yarn.lock", "poetry.lock", "Pipfile.lock"}
    locks = {
        path
        for path in tracked
        if Path(path).name in names
        or (path.startswith("requirements/") and path.endswith(".txt"))
        or (Path(path).name.startswith("pylock") and path.endswith(".toml"))
    }
    python_locks = {
        "uv.lock",
        *[p.relative_to(REPOSITORY_ROOT).as_posix() for p in (REPOSITORY_ROOT / "requirements").glob("ci-*.txt")],
    }
    scan = (REPOSITORY_ROOT / ".github/workflows/osv-scan.yml").read_text(encoding="utf-8")
    assert "'*package-lock.json'" in scan
    assert locks <= python_locks | {
        ".github/requirements/pnpm/package-lock.json",
        "scpn-control-rs/Cargo.lock",
        "scpn-control-rs/fuzz/Cargo.lock",
        "studio-web/pnpm-lock.yaml",
    }
