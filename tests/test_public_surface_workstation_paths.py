# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Public-surface workstation-path guard tests.
"""Tests that public data and documentation name no workstation or private workspace path."""

from __future__ import annotations

import pytest

from tools.check_public_surface_hygiene import (
    DATA_SURFACE_SUFFIXES,
    REPO_ROOT,
    Finding,
    scan_repository,
    scan_text,
)


def _categories(path: str, text: str) -> list[str]:
    """Return the path-rule categories one payload yields."""
    return [
        finding.category
        for finding in scan_text(path, text)
        if finding.category in {"workstation path", "private workspace path"}
    ]


@pytest.mark.parametrize(
    "line",
    [
        '"manifest_path": "/media/someone/disk/dataset/manifest.json"',
        '"python": "/home/someone/.venv/bin/python"',
        "cache at /mnt/scratch/run/out.json",
        "see /Users/someone/project/notes",
        '"config_path": "C:\\\\Users\\\\someone\\\\AppData\\\\Local\\\\Temp\\\\run\\\\a.json"',
        r"C:\Users\someone\Documents\run.json",
        "c:/users/someone/run.json",
        r"D:\Documents and Settings\someone\run.json",
    ],
)
def test_workstation_paths_are_findings_on_data_surfaces(line: str) -> None:
    """Per-user, mounted-volume and Windows profile paths are refused on data surfaces."""
    for suffix in (".json", ".md", ".txt", ".yaml"):
        assert _categories(f"validation/reports/example{suffix}", line + "\n") == ["workstation path"]


def test_workstation_paths_inside_markdown_fences_are_findings() -> None:
    """A fenced example in documentation still publishes the path."""
    text = "```\npython /home/someone/run.py\n```\n"
    assert _categories("docs/example.md", text) == ["workstation path"]


@pytest.mark.parametrize(
    "line",
    [
        '"config_path": "<temporary-directory>/nominal.json"',
        '"manifest_path": "<dataset-archive>/campaign01/manifest.json"',
        "/opt/solver/bin/run",
        "src/home/notes.md",
        ".venv/bin/python",
        "mnt/relative/path",
        "https://example.org/home/someone/page",
    ],
)
def test_portable_and_system_paths_are_not_findings(line: str) -> None:
    """Placeholders, relative paths, system directories and URLs are not workstation paths."""
    assert _categories("validation/reports/example.json", line + "\n") == []


def test_source_code_keeps_synthetic_path_examples() -> None:
    """Source files are not data surfaces, so their synthetic examples stay allowed."""
    assert ".py" not in DATA_SURFACE_SUFFIXES
    assert _categories("tests/test_example.py", 'path = "/home/operator/solver"\n') == []


@pytest.mark.parametrize("marker", ["agentic_group_workspace/", "agentic-shared/", "04_ARCANE_SAPIENCE/"])
def test_private_workspace_markers_are_findings_in_markdown_and_json(marker: str) -> None:
    """Markdown and JSON may not name a private workspace directory."""
    line = f"see {marker}notes\n"
    assert _categories("docs/example.md", line) == ["private workspace path"]
    assert _categories("validation/reports/example.json", line) == ["private workspace path"]


def test_private_workspace_markers_in_configuration_are_not_findings() -> None:
    """Guard configuration may list the private prefixes it excludes."""
    assert _categories("tools/example_policy.toml", 'exclude = ["04_ARCANE_SAPIENCE/"]\n') == []


def test_one_finding_per_line_names_the_line() -> None:
    """A line with several paths yields one finding that carries the line."""
    findings = [
        finding
        for finding in scan_text("docs/example.md", "a\n/home/x/a /media/y/b\n")
        if finding.category == "workstation path"
    ]
    assert findings == [Finding("docs/example.md", 2, "workstation path", "/home/x/a /media/y/b")]


def test_repository_data_surfaces_carry_no_workstation_path() -> None:
    """The tracked repository passes the workstation-path rules."""
    findings = [
        finding
        for finding in scan_repository(REPO_ROOT)
        if finding.category in {"workstation path", "private workspace path"}
    ]
    assert findings == []
