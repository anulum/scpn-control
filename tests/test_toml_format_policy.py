# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — TOML formatting policy tests
"""Every hand-written TOML file but the byte-frozen ones stays toml-sort formatted.

The pre-commit workflow runs every hook on all files, so these tests pin the
wiring. The hook checks the TOML file type with the shared toml-sort settings.
Its exclusions are the cargo-written lock files and the two files whose bytes a
reviewed-update guard holds fixed. The tool comes from the hash-locked lint lock.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
_EXCLUDED = (
    "pyproject.toml",
    "tools/source_header_policy.toml",
    "scpn-control-rs/Cargo.lock",
    "scpn-control-rs/fuzz/Cargo.lock",
)


def _hook() -> dict[str, Any]:
    """Return the toml-sort hook entry of the pre-commit configuration."""
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    (hook,) = [hook for repo in config["repos"] for hook in repo["hooks"] if hook["id"] == "toml-sort"]
    assert isinstance(hook, dict)
    return hook


def test_hook_checks_toml_with_the_shared_settings() -> None:
    """The hook runs in check mode: tables keep their order, inline arrays use four spaces and a trailing comma."""
    hook = _hook()
    assert hook["entry"] == (
        "toml-sort --check --no-sort-tables --spaces-indent-inline-array 4 --trailing-comma-inline-array"
    )
    assert hook["types"] == ["toml"]
    assert "files" not in hook


def test_exclusions_are_exactly_the_generated_and_guarded_files() -> None:
    """The exclusion pattern matches the four named files and no other tracked file."""
    pattern = re.compile(_hook()["exclude"])
    assert all(pattern.fullmatch(path) for path in _EXCLUDED)
    git = shutil.which("git")
    assert git is not None
    listed = subprocess.run(
        [git, "ls-files", "-z", "--", "*.toml", "Cargo.lock", "*/Cargo.lock"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    ).stdout.decode("utf-8")
    tracked = [name for name in listed.split("\0") if name]
    assert sorted(path for path in tracked if pattern.fullmatch(path)) == sorted(_EXCLUDED)


def test_guarded_files_are_byte_frozen_by_their_guards() -> None:
    """Each guarded exclusion exists because a selector refuses any byte change without a reviewed update."""
    python_checks = (ROOT / "tools/changed_python_checks.py").read_text(encoding="utf-8")
    assert 'config = repo / "pyproject.toml"' in python_checks
    assert "Changed Python requires an explicitly reviewed original native configuration." in python_checks
    selector = (ROOT / "tools/source_quality_scope.py").read_text(encoding="utf-8")
    assert 'policy_path = repo / "tools/source_header_policy.toml"' in selector
    assert "if policy_path.read_bytes() != original_policy:" in selector


def test_toml_sort_comes_from_the_hash_locked_lint_lock() -> None:
    """The workflow installs ci-lint.txt, which pins toml-sort by version and hash."""
    lock = (ROOT / "requirements/ci-lint.txt").read_text(encoding="utf-8")
    assert re.search(r"^toml-sort==\d+\.\d+\.\d+ \\\n    --hash=sha256:[0-9a-f]{64}", lock, re.MULTILINE)
    workflow = (ROOT / ".github/workflows/pre-commit.yml").read_text(encoding="utf-8")
    assert "pip install --require-hashes -r requirements/ci-lint.txt" in workflow
