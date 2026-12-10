# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — CI runner image policy tests
"""Linux CI jobs run on one pinned Ubuntu image, never on a moving label.

The ``ubuntu-latest`` label moves to a new Ubuntu release on GitHub's schedule.
A new image can lack the Ubuntu package archive or ship different package
versions, so pinned ``apt-get`` installs and pinned compiler versions would
fail without any change in this repository. Every Linux job therefore names
``ubuntu-24.04`` explicitly, in ``runs-on`` and in matrix ``os`` values alike.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_WORKFLOWS = sorted((ROOT / ".github/workflows").glob("*.yml"))
_UBUNTU = re.compile(r"\bubuntu-[0-9a-z.]+\b")


def test_no_workflow_uses_a_moving_ubuntu_label() -> None:
    """No workflow names ubuntu-latest anywhere."""
    offenders = [path.name for path in _WORKFLOWS if "ubuntu-latest" in path.read_text(encoding="utf-8")]
    assert offenders == []


def test_every_ubuntu_label_is_the_pinned_image() -> None:
    """Each Ubuntu runner label in every workflow is ubuntu-24.04."""
    labels = {label for path in _WORKFLOWS for label in _UBUNTU.findall(path.read_text(encoding="utf-8"))}
    assert labels == {"ubuntu-24.04"}


def test_native_coverage_selects_the_pinned_lane() -> None:
    """The native coverage contract looks for the Python 3.12 lane on the pinned image."""
    source = (ROOT / "tools/native_coverage_contracts/_steps.py").read_text(encoding="utf-8")
    assert 'selected = {"python-version": "3.12", "os": "ubuntu-24.04"}' in source
