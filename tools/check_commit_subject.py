# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Commit subject check
"""Check that a commit message subject matches the selected Conventional Commits pattern."""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

MAX_MESSAGE_BYTES = 65_536


@dataclass(frozen=True)
class SubjectIssue:
    """Name one commit-subject refusal without echoing the received message.

    Parameters
    ----------
    path : str
        Fixed diagnostic location: the message file argument or the pattern.
    code : str
        Authored diagnostic identifier.
    exit_code : int
        Refusal (2), unavailable input (3), or invalid invocation (4).
    """

    path: str
    code: str
    exit_code: int = 2


@dataclass(frozen=True)
class SubjectReport:
    """Retain the outcome of one subject check.

    Parameters
    ----------
    reasons : tuple of SubjectIssue
        Every diagnosis; empty when the subject matches.
    """

    reasons: tuple[SubjectIssue, ...]

    @property
    def exit_code(self) -> int:
        """Return invocation, availability, refusal, then success precedence."""
        return max((issue.exit_code for issue in self.reasons), default=0)

    def as_dict(self) -> dict[str, object]:
        """Return the named report without the received message text."""
        return {
            "gate": "commit_subject",
            "scope": "first_message_line",
            "status": {0: "pass", 2: "refused", 3: "unavailable", 4: "invalid"}[self.exit_code],
            "reasons": [{"path": issue.path, "code": issue.code} for issue in self.reasons],
        }


def check_commit_subject(message: Path, pattern: str) -> SubjectReport:
    """Match the first line of a commit message file against ``pattern``.

    Parameters
    ----------
    message : pathlib.Path
        Commit message file as Git passes it to the commit-msg hook.
    pattern : str
        Regular expression the subject must match from its first character.

    Returns
    -------
    SubjectReport
        A pass, or the refusal with a fixed reason code.
    """
    try:
        compiled = re.compile(pattern)
    except re.error:
        return SubjectReport((SubjectIssue("pattern", "pattern_invalid", 4),))
    try:
        with message.open("rb") as stream:
            data = stream.read(MAX_MESSAGE_BYTES + 1)
    except OSError:
        return SubjectReport((SubjectIssue("message", "message_unavailable", 3),))
    if len(data) > MAX_MESSAGE_BYTES:
        return SubjectReport((SubjectIssue("message", "message_too_large"),))
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return SubjectReport((SubjectIssue("message", "message_not_utf8"),))
    subject = text.split("\n", 1)[0].rstrip("\r")
    if not subject.strip():
        return SubjectReport((SubjectIssue("message", "subject_empty"),))
    if compiled.match(subject) is None:
        return SubjectReport((SubjectIssue("message", "subject_not_conventional"),))
    return SubjectReport(())


def main(argv: list[str] | None = None, *, stdout: TextIO | None = None) -> int:
    """Run the subject check as the commit-msg hook does.

    Parameters
    ----------
    argv : list of str or None
        Explicit arguments; None reads the process arguments.
    stdout : typing.TextIO or None
        Report stream; None uses the process standard output.

    Returns
    -------
    int
        Zero for a matching subject, 2 for a refused one, 3 for an unreadable
        message and 4 for an invalid invocation or pattern.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pattern", required=True)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("message", type=Path)
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 0 if exc.code == 0 else 4
    report = check_commit_subject(args.message, args.pattern)
    document = report.as_dict()
    text = json.dumps(document, indent=2) if args.json else "Commit subject: " + str(document["status"])
    try:
        output = sys.stdout if stdout is None else stdout
        output.write(text + "\n")
        output.flush()
    except (OSError, ValueError):
        return max(report.exit_code, 3)
    return report.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
