# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — YAML lint policy tests
"""Every YAML file stays under a strict, hash-locked yamllint hook.

The pre-commit workflow runs every hook on all files, so these tests pin the
wiring: the hook runs yamllint in strict mode on the YAML file type, its style
keeps the shared rule set, and the tool comes from the hash-locked lint lock
that the workflow installs.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _hook() -> dict[str, Any]:
    """Return the yamllint hook entry of the pre-commit configuration."""
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    (hook,) = [hook for repo in config["repos"] for hook in repo["hooks"] if hook["id"] == "yamllint"]
    assert isinstance(hook, dict)
    return hook


def test_hook_runs_strict_yamllint_on_every_yaml_file() -> None:
    """Warnings fail the hook, and no file filter narrows the YAML type."""
    hook = _hook()
    assert hook["entry"] == "yamllint --strict"
    assert hook["types"] == ["yaml"]
    assert "files" not in hook
    assert "exclude" not in hook


def test_style_keeps_the_shared_rule_set() -> None:
    """The style extends the default rules and relaxes only line length and document start."""
    style = yaml.safe_load((ROOT / ".yamllint.yml").read_text(encoding="utf-8"))
    assert style["extends"] == "default"
    assert style["rules"] == {
        "line-length": "disable",
        "document-start": "disable",
        "truthy": {"check-keys": False},
        "indentation": {"spaces": 2, "indent-sequences": "consistent"},
        "comments": {"min-spaces-from-content": 1},
    }


def test_yamllint_comes_from_the_hash_locked_lint_lock() -> None:
    """The workflow installs ci-lint.txt, which pins yamllint by version and hash."""
    lock = (ROOT / "requirements/ci-lint.txt").read_text(encoding="utf-8")
    assert re.search(r"^yamllint==\d+\.\d+\.\d+ \\\n    --hash=sha256:[0-9a-f]{64}", lock, re.MULTILINE)
    workflow = (ROOT / ".github/workflows/pre-commit.yml").read_text(encoding="utf-8")
    assert "pip install --require-hashes -r requirements/ci-lint.txt" in workflow
