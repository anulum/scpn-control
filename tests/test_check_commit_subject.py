# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Commit subject check tests
"""Exercise the commit-subject check, its hook wiring and its CI backstop.

The pattern is read from the commit-msg hook configuration, so the tests check
the rule as it is installed. The CI backstop must use the same pattern, and a
plain ``pre-commit install`` must install the commit-msg hooks.
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from tools.check_commit_subject import check_commit_subject, main

ROOT = Path(__file__).resolve().parents[1]


def _config() -> dict[str, Any]:
    """Return the pre-commit configuration as a mapping."""
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    assert isinstance(config, dict)
    return config


def _pattern() -> str:
    """Return the pattern exactly as the commit-msg hook configures it."""
    hooks = [hook for repo in _config()["repos"] for hook in repo["hooks"] if hook["id"] == "conventional-subject"]
    assert len(hooks) == 1
    assert hooks[0]["stages"] == ["commit-msg"]
    arguments = hooks[0]["args"]
    assert arguments[0] == "--pattern"
    return str(arguments[1])


def _message(tmp_path: Path, text: str | bytes) -> Path:
    """Write a commit message file as Git hands it to the hook."""
    path = tmp_path / "COMMIT_EDITMSG"
    path.write_bytes(text.encode("utf-8") if isinstance(text, str) else text)
    return path


def test_plain_install_installs_the_commit_msg_hooks() -> None:
    """A plain install covers both hook types, and unstaged hooks run only before the commit."""
    config = _config()
    assert config["default_install_hook_types"] == ["pre-commit", "commit-msg"]
    assert config["default_stages"] == ["pre-commit"]


def test_ci_backstop_uses_the_hook_pattern() -> None:
    """The CI range check refuses exactly what the local hook refuses."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci-static-governance.yml").read_text(encoding="utf-8"))
    steps = workflow["jobs"]["commit-authorship"]["steps"]
    (step,) = [step for step in steps if step.get("name") == "Verify commit authorship lines and subject form"]
    assert step["env"]["SUBJECT_PATTERN"] == _pattern()
    assert 'tools/check_commit_subject.py --pattern "$SUBJECT_PATTERN"' in step["run"]


@pytest.mark.parametrize(
    "subject",
    [
        "feat: add the first record schema",
        "fix(docs): link the threat model",
        "chore!: drop the preview banner",
        "security: pin the hardening action",
        "test(pid): kill 14 of 15 mutation survivors and lower the ceiling to 1",
        "build(deps): move serde to 1.0.230 after 1.0.229 was yanked",
        "ci(lint): run ShellCheck on every shell script",
    ],
)
def test_conventional_subjects_pass(tmp_path: Path, subject: str) -> None:
    """Accept typed subjects, with or without a scope and the breaking-change mark."""
    message = _message(tmp_path, subject + "\n\nBody text.\n\nSeat: 0000\n")
    assert check_commit_subject(message, _pattern()).exit_code == 0


@pytest.mark.parametrize(
    "subject",
    [
        "Add the record schema",
        "feat:missing space",
        "Feat: capitalised type",
        "wip: unfinished",
        "feat(): empty",
        "deps(rust): a type outside the uniform list",
    ],
)
def test_other_subjects_are_refused(tmp_path: Path, subject: str) -> None:
    """Refuse an untyped, malformed, capitalised, unknown or empty-scope subject."""
    report = check_commit_subject(_message(tmp_path, subject + "\n"), _pattern())
    assert report.as_dict()["reasons"] == [{"path": "message", "code": "subject_not_conventional"}]
    assert report.exit_code == 2


@pytest.mark.parametrize(
    ("content", "code"),
    [
        ("\n\nfeat: late subject\n", "subject_empty"),
        (b"\xff\xfe", "message_not_utf8"),
        (b"f" * 65_537, "message_too_large"),
    ],
    ids=["empty-first-line", "not-utf8", "oversized"],
)
def test_empty_undecodable_and_oversized_messages_are_refused(tmp_path: Path, content: str | bytes, code: str) -> None:
    """Refuse a message whose first line is empty, that is not UTF-8 or that exceeds the bound."""
    report = check_commit_subject(_message(tmp_path, content), _pattern())
    assert {issue.code for issue in report.reasons} == {code}
    assert report.exit_code == 2


def test_unreadable_message_and_invalid_pattern(tmp_path: Path) -> None:
    """Report an unreadable message as unavailable and a broken pattern as invalid."""
    missing = check_commit_subject(tmp_path / "absent", _pattern())
    assert (missing.exit_code, missing.as_dict()["status"]) == (3, "unavailable")
    broken = check_commit_subject(_message(tmp_path, "feat: x\n"), "(")
    assert (broken.exit_code, broken.as_dict()["status"]) == (4, "invalid")


def test_report_never_echoes_the_message(tmp_path: Path) -> None:
    """The report names the gate and reason codes, never the received text."""
    report = check_commit_subject(_message(tmp_path, "secret subject text\n"), _pattern())
    document = report.as_dict()
    assert document == {
        "gate": "commit_subject",
        "scope": "first_message_line",
        "status": "refused",
        "reasons": [{"path": "message", "code": "subject_not_conventional"}],
    }
    assert "secret" not in json.dumps(document)


def test_public_cli_and_report_streams(tmp_path: Path) -> None:
    """Exercise the real CLI, its JSON and plain reports, bad arguments and an unusable stream."""
    message = _message(tmp_path, "docs: explain the bus factor\n")
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools/check_commit_subject.py"), "--pattern", _pattern(), "--json", str(message)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["status"] == "pass"
    refused = _message(tmp_path, "Record the plain install\n")
    plain = io.StringIO()
    assert main(["--pattern", _pattern(), str(refused)], stdout=plain) == 2
    assert plain.getvalue() == "Commit subject: refused\n"
    assert main(["--help"], stdout=io.StringIO()) == 0
    assert main(["--unknown"], stdout=io.StringIO()) == 4
    closed = io.StringIO()
    closed.close()
    assert main(["--pattern", _pattern(), str(message)], stdout=closed) == 3
