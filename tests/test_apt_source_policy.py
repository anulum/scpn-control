# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — apt source policy of the workflows
"""Every apt update in CI drops the runner's packages.microsoft.com source first.

The hosted runner image carries a packages.microsoft.com apt source that no job
needs. When that service fails, ``apt-get update`` exits non-zero and an unrelated
install step fails the run. Each step that updates apt therefore removes the
sources that name it beforehand, with a loop that is safe under ``bash -e`` when
no such source exists.
"""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
REMOVAL = (
    "for source in /etc/apt/sources.list.d/*; do\n"
    "  if grep -q 'packages\\.microsoft\\.com' \"$source\"; then"
    ' sudo rm -f -- "$source"; fi\n'
    "done\n"
)


def _run_blocks() -> list[tuple[str, str, str]]:
    """Return ``(workflow, step name, run text)`` of every step that runs a script."""
    blocks: list[tuple[str, str, str]] = []
    for path in WORKFLOWS:
        document = yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
        jobs = document.get("jobs") or {}
        for job in jobs.values():
            for step in job.get("steps") or []:
                run = step.get("run")
                if isinstance(run, str):
                    blocks.append((path.name, str(step.get("name")), run))
    return blocks


def test_every_apt_update_first_drops_the_microsoft_source() -> None:
    """Each step that updates apt removes the Microsoft source before the update."""
    updates = [block for block in _run_blocks() if "apt-get update" in block[2]]
    assert len(updates) == 10
    for workflow, name, text in updates:
        assert REMOVAL in text, (workflow, name)
        assert text.index(REMOVAL) < text.index("apt-get update"), (workflow, name)


def test_the_removal_loop_only_removes_sources_that_name_the_service() -> None:
    """The loop deletes a source only after grep matched it, and hides no failure."""
    assert 'rm -f -- "$source"' in REMOVAL
    assert REMOVAL.index("grep -q") < REMOVAL.index("rm -f")
    assert "|| true" not in REMOVAL
