# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Markdown structure policy tests
"""Every hand-written Markdown file stays clean under the shared pymarkdown rules.

The pre-commit workflow runs every hook on all files, so these tests pin the
wiring. The hook checks the Markdown file type with the rules in
``.pymarkdown.yml``. Its exclusions are the reports that validation runs write,
which are kept unchanged as evidence, and the journal manuscripts, whose venue
format the rules reject. The tool comes from the hash-locked lint lock.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
_EXCLUDE = r"^(validation/reports/|papers/submissions/[^/]+/manuscript\.md$)"


def _hook() -> dict[str, Any]:
    """Return the pymarkdown hook entry of the pre-commit configuration."""
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    (hook,) = [hook for repo in config["repos"] for hook in repo["hooks"] if hook["id"] == "pymarkdown"]
    assert isinstance(hook, dict)
    return hook


def _tracked_markdown() -> list[str]:
    """Return every tracked Markdown path."""
    git = shutil.which("git")
    assert git is not None
    listed = subprocess.run(
        [git, "ls-files", "-z", "--", "*.md"], cwd=ROOT, capture_output=True, check=True
    ).stdout.decode("utf-8")
    return [name for name in listed.split("\0") if name]


def test_hook_scans_markdown_with_the_repository_rules() -> None:
    """The hook scans the Markdown file type and reads its rules from the repository configuration."""
    hook = _hook()
    assert hook["entry"] == "pymarkdown scan"
    assert hook["types"] == ["markdown"]
    assert "files" not in hook
    assert hook["exclude"] == _EXCLUDE


def test_exclusions_are_only_validation_reports_and_venue_manuscripts() -> None:
    """Every excluded file is a validation report or a manuscript that opens with venue front matter."""
    pattern = re.compile(_hook()["exclude"])
    excluded = [path for path in _tracked_markdown() if pattern.match(path)]
    manuscripts = [path for path in excluded if path.startswith("papers/")]
    assert manuscripts
    assert all(path.startswith("validation/reports/") for path in excluded if path not in manuscripts)
    for path in manuscripts:
        assert (ROOT / path).read_text(encoding="utf-8").startswith("---\ntitle: ")
    assert not pattern.match("papers/submissions/README.md")
    assert not pattern.match("docs/validation.md")


def test_rules_relax_only_line_length_and_first_line_heading() -> None:
    """Only two rules are switched off; inline HTML and duplicate headings keep narrow allowances."""
    plugins = yaml.safe_load((ROOT / ".pymarkdown.yml").read_text(encoding="utf-8"))["plugins"]
    disabled = sorted(rule for rule, settings in plugins.items() if settings.get("enabled") is False)
    assert disabled == ["md013", "md041"]
    assert plugins["md033"] == {"allowed_elements": "!--,a,br,em,img,p,strong,sub,sup"}
    assert plugins["md024"] == {"siblings_only": True}
    assert sorted(plugins) == ["md013", "md024", "md033", "md041"]


def test_pymarkdown_comes_from_the_hash_locked_lint_lock() -> None:
    """The workflow installs ci-lint.txt, which pins pymarkdownlnt by version and hash."""
    lock = (ROOT / "requirements/ci-lint.txt").read_text(encoding="utf-8")
    assert re.search(r"^pymarkdownlnt==\d+\.\d+\.\d+ \\\n    --hash=sha256:[0-9a-f]{64}", lock, re.MULTILINE)
    workflow = (ROOT / ".github/workflows/pre-commit.yml").read_text(encoding="utf-8")
    assert "pip install --require-hashes -r requirements/ci-lint.txt" in workflow
