# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — maintainer records agreement.
"""CODEOWNERS names accounts GitHub accepts, and the maintainer records agree.

The repository belongs to the personal account ``anulum``. A repository owned by
a personal account cannot give a team access, so a team such as ``@org/team`` is
an unknown owner there and GitHub ignores the rule. Every owner must therefore
be a user handle that MAINTAINERS.md lists.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, cast

import yaml

ROOT = Path(__file__).resolve().parents[1]
HANDLE = re.compile(r"^@[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")


def _owner_rules() -> list[tuple[str, list[str]]]:
    """Return the CODEOWNERS rules as (pattern, owners) pairs, in file order."""
    rules = []
    for line in (ROOT / ".github" / "CODEOWNERS").read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            pattern, *owners = stripped.split()
            rules.append((pattern, owners))
    return rules


def _maintainer_handles() -> set[str]:
    """Return the GitHub handles that MAINTAINERS.md links."""
    text = (ROOT / "MAINTAINERS.md").read_text(encoding="utf-8")
    return set(re.findall(r"\[(@[A-Za-z0-9-]+)\]\(https://github\.com/[A-Za-z0-9-]+\)", text))


def test_every_rule_names_user_handles_only() -> None:
    """Each rule has an owner, and every owner is a user handle, not a team of an organisation."""
    rules = _owner_rules()
    assert rules
    for pattern, owners in rules:
        assert owners, pattern
        for owner in owners:
            assert HANDLE.match(owner), (pattern, owner)


def test_every_code_owner_is_a_listed_maintainer() -> None:
    """A code owner is a maintainer that MAINTAINERS.md lists with a link to the account."""
    handles = _maintainer_handles()
    assert handles
    owners = {owner for _, rule_owners in _owner_rules() for owner in rule_owners}
    assert owners <= handles, sorted(owners - handles)


def test_the_maintainer_records_agree() -> None:
    """The GOVERNANCE.md project lead is a listed maintainer, administrator and core-team member."""
    governance = (ROOT / "GOVERNANCE.md").read_text(encoding="utf-8")
    lead = re.search(r"## Project Lead\s+\*\*([^*]+)\*\*", governance)
    assert lead
    maintainers = (ROOT / "MAINTAINERS.md").read_text(encoding="utf-8")
    assert f"| {lead.group(1)} (" in maintainers
    insights = cast("dict[str, Any]", yaml.safe_load((ROOT / "SECURITY-INSIGHTS.yml").read_text(encoding="utf-8")))
    assert lead.group(1) in {admin["name"] for admin in insights["project"]["administrators"]}
    assert lead.group(1) in {member["name"] for member in insights["repository"]["core-team"]}
    assert "/maintainers" not in governance


def test_maintainers_states_the_bus_factor() -> None:
    """MAINTAINERS.md states the bus factor and that no second person has release access."""
    text = (ROOT / "MAINTAINERS.md").read_text(encoding="utf-8")
    assert "## Bus factor" in text
    assert "The bus factor is one." in text and "no second person has release access" in text
