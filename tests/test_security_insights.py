# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Security Insights structure and truth.
"""Hold SECURITY-INSIGHTS.yml to Security Insights 2.2.0 and to what the repository runs.

The structural checks cover the fields and value forms of schema 2.2.0 that the
file uses. The truth checks tie each listed tool to the workflow or hook that
runs it, and its ``adhoc`` flag to whether that workflow can be started on
demand, so the file cannot claim a scanner the repository no longer runs.
"""

from __future__ import annotations

import datetime
import re
from pathlib import Path
from typing import Any, cast

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
REPOSITORY = "https://github.com/anulum/scpn-control"
URL = re.compile(r"^https://[^\s]+$")
EMAIL = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
STATUSES = {"active", "abandoned", "concept", "inactive", "moved", "suspended", "unsupported", "WIP"}
TOOL_TYPES = {"fuzzing", "container", "secret", "SCA", "SAST", "other"}

# Tool name -> (file that carries its command, text of that command, workflow that runs it).
TOOL_CARRIERS: dict[str, tuple[str, str, str]] = {
    "CodeQL": ("codeql.yml", "github/codeql-action/analyze@", "codeql.yml"),
    "Bandit": ("ci-security-supply-chain.yml", "bandit -r src/scpn_control/ -c pyproject.toml", "ci.yml"),
    "Semgrep": ("ci-security-supply-chain.yml", "semgrep scan", "ci.yml"),
    "Gitleaks": ("../../.pre-commit-config.yaml", "id: gitleaks", "pre-commit.yml"),
    "pip-audit": ("ci-security-supply-chain.yml", "python -m pip_audit", "ci.yml"),
    "OSV-Scanner": ("osv-scan.yml", "osv-scanner", "osv-scan.yml"),
    "cargo-audit": ("ci-security-supply-chain.yml", "cargo audit", "ci.yml"),
    "cargo-deny": ("ci-security-supply-chain.yml", "cargo deny", "ci.yml"),
    "pnpm audit": ("ci-security-supply-chain.yml", "tools/pnpm_audit_gate.py", "ci.yml"),
    "dependency-review-action": ("dependency-review.yml", "actions/dependency-review-action@", "dependency-review.yml"),
    "cargo-fuzz": ("fuzz-nightly.yml", "cargo install cargo-fuzz", "fuzz-nightly.yml"),
    "zizmor": ("ci-static-governance.yml", "zizmor --offline", "ci.yml"),
    "OpenSSF Scorecard": ("scorecard.yml", "ossf/scorecard-action@", "scorecard.yml"),
}


def _document() -> dict[str, Any]:
    """Return SECURITY-INSIGHTS.yml as a mapping."""
    loaded = yaml.safe_load((ROOT / "SECURITY-INSIGHTS.yml").read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return cast("dict[str, Any]", loaded)


def _contact(value: object) -> None:
    """Assert one Security Insights contact: a name, a primary flag and an e-mail address."""
    assert isinstance(value, dict)
    assert isinstance(value["name"], str) and value["primary"] in (True, False)
    assert EMAIL.match(str(value["email"]))


def _repository_url(url: object) -> Path:
    """Map a link to a file of this repository onto its path and require that it exists."""
    text = str(url)
    prefix = REPOSITORY + "/blob/main/"
    assert text.startswith(prefix), text
    path = ROOT / text.removeprefix(prefix)
    assert path.is_file(), text
    return path


def _triggers(workflow: str) -> set[str]:
    """Return the event names that start one workflow."""
    loaded = yaml.safe_load((WORKFLOWS / workflow).read_text(encoding="utf-8"))
    events = loaded.get("on", loaded.get(True))
    return set(events) if isinstance(events, dict) else {str(events)}


def test_header_dates_version_and_url() -> None:
    """The header names schema 2.2.0, ISO dates not in the future and the file's own URL."""
    header = _document()["header"]
    assert header["schema-version"] == "2.2.0"
    for key in ("last-updated", "last-reviewed"):
        assert datetime.date.fromisoformat(str(header[key])) <= datetime.datetime.now(datetime.UTC).date()
    assert _repository_url(header["url"]) == ROOT / "SECURITY-INSIGHTS.yml"


def test_project_contacts_reporting_and_documents() -> None:
    """The project names its administrator, a private reporting route and documents that exist."""
    project = _document()["project"]
    assert project["administrators"]
    for contact in project["administrators"]:
        _contact(contact)
    reporting = project["vulnerability-reporting"]
    assert reporting["reports-accepted"] is True and reporting["bug-bounty-available"] is False
    _contact(reporting["contact"])
    assert _repository_url(reporting["policy"]) == ROOT / "SECURITY.md"
    _repository_url(project["roadmap"])
    for key in ("code-of-conduct", "support-policy"):
        _repository_url(project["documentation"][key])
    for repository in project["repositories"]:
        assert repository["url"] == REPOSITORY


def test_repository_status_licence_documents_and_release() -> None:
    """Status, licence, documents and distribution points use the schema's value forms."""
    repository = _document()["repository"]
    assert repository["url"] == REPOSITORY and repository["status"] in STATUSES
    for contact in repository["core-team"]:
        _contact(contact)
    for licence in (repository["license"], repository["release"]["license"]):
        assert licence == {"url": REPOSITORY + "/blob/main/LICENSE", "expression": "AGPL-3.0-or-later"}
    for path in repository["documentation"].values():
        _repository_url(path)
    _repository_url(repository["release"]["changelog"])
    points = repository["release"]["distribution-points"]
    assert [point["uri"] for point in points] == [
        "https://pypi.org/project/scpn-control/",
        REPOSITORY + "/releases",
    ]


def test_every_tool_uses_the_schema_value_forms() -> None:
    """Each tool has a known type, rulesets, the three integration flags and no results."""
    tools = _document()["repository"]["security"]["tools"]
    assert tools
    for tool in tools:
        assert tool["type"] in TOOL_TYPES and tool["rulesets"]
        assert set(tool["integration"]) == {"adhoc", "ci", "release"}
        assert all(isinstance(flag, bool) for flag in tool["integration"].values())
        assert tool["results"] == {}


@pytest.mark.parametrize("name", sorted(TOOL_CARRIERS))
def test_listed_tool_runs_where_its_flags_say(name: str) -> None:
    """The tool's command is in the file that runs it; ad hoc means its workflow starts on demand."""
    tools = {tool["name"]: tool for tool in _document()["repository"]["security"]["tools"]}
    carrier, command, workflow = TOOL_CARRIERS[name]
    assert command in (WORKFLOWS / carrier).read_text(encoding="utf-8")
    flags = tools[name]["integration"]
    assert flags["ci"] is True and flags["release"] is False
    assert flags["adhoc"] is ("workflow_dispatch" in _triggers(workflow))


def test_the_tool_list_is_exactly_the_tools_with_a_known_carrier() -> None:
    """No listed tool lacks a carrier, and no carrier lacks its listing."""
    names = [tool["name"] for tool in _document()["repository"]["security"]["tools"]]
    assert sorted(names) == sorted(TOOL_CARRIERS)


def test_semgrep_rulesets_are_the_configs_the_scan_passes() -> None:
    """The Semgrep rulesets are exactly the ``--config`` values of the CI scan."""
    tools = {tool["name"]: tool for tool in _document()["repository"]["security"]["tools"]}
    workflow = (WORKFLOWS / "ci-security-supply-chain.yml").read_text(encoding="utf-8")
    assert tools["Semgrep"]["rulesets"] == re.findall(r"--config (\S+)", workflow)


def test_security_policy_supports_the_current_release_line() -> None:
    """SECURITY.md supports the minor line of the package version and no older one."""
    version = re.search(r'^version\s*=\s*"(\d+)\.(\d+)\.', (ROOT / "pyproject.toml").read_text(encoding="utf-8"), re.M)
    assert version
    line = f"{version.group(1)}.{version.group(2)}"
    policy = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
    assert f"| {line}.x  | :white_check_mark: |" in policy
    assert f"| < {line}  | :x:                |" in policy
