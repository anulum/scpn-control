# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — numbers that JSON does not have tests.
"""No module writes NaN or Infinity by accident, and a report says ``null`` instead."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import pytest

from scpn_control._json_text import finite_or_null
from scpn_control.core.integrated_scenario_coupling_audit import (
    audit_scenario_coupling,
    save_scenario_coupling_report,
)
from scpn_control.core.integrated_scenario_presets import iter_baseline_scenario

ROOT = Path(__file__).resolve().parents[1]
#: Version 1 of this evidence writes the infinite growth time of a stable plant on purpose.
EXTENDED = {"src/scpn_control/control/_rzip_calibration.py", "src/scpn_control/control/rzip_model.py"}
SOURCES = sorted(path for path in (ROOT / "src").rglob("*.py") if "json.dump" in path.read_text(encoding="utf-8"))


def _choices(path: Path) -> list[bool | None]:
    """Return what each ``json.dump`` or ``json.dumps`` of a module says about such numbers."""
    choices: list[bool | None] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"dump", "dumps"}
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "json"
        ):
            said = [option.value for option in node.keywords if option.arg == "allow_nan"]
            choices.append(bool(said[0].value) if said and isinstance(said[0], ast.Constant) else None)
    return choices


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: path.relative_to(ROOT).as_posix())
def test_every_writer_says_what_it_does_with_such_a_number(path: Path) -> None:
    """Without the argument Python writes text that no other parser accepts."""
    expected = path.relative_to(ROOT).as_posix() in EXTENDED
    assert set(_choices(path)) <= {expected}


def test_null_stands_for_each_such_number_at_every_depth() -> None:
    """Finite numbers, integers beyond the range of a double and other values stay as they are."""
    value: dict[str, object] = {
        "a": [1.5, math.nan, (math.inf, {"b": -math.inf})],
        "n": 10**400,
        "t": True,
        "s": "NaN",
        "z": None,
    }
    clean = finite_or_null(value)
    assert clean == {"a": [1.5, None, [None, {"b": None}]], "n": 10**400, "t": True, "s": "NaN", "z": None}
    assert json.loads(json.dumps(clean, allow_nan=False)) == clean
    untouched = value["a"]
    assert isinstance(untouched, list)
    assert math.isnan(untouched[1])


def _strict(text: str) -> object:
    """Parse as a browser does, which knows no NaN and no Infinity."""

    def refuse(name: str) -> object:
        """Refuse a name that JSON does not know."""
        raise ValueError(name)

    return json.loads(text, parse_constant=refuse)


def test_the_audit_of_an_empty_trajectory_is_a_document_for_every_parser(tmp_path: Path) -> None:
    """Its two bounds are infinite; the file said ``Infinity`` before."""
    audit = audit_scenario_coupling([], iter_baseline_scenario(), scenario_name="empty")
    assert audit.metadata.max_abs_current_deviation_MA == math.inf
    path = tmp_path / "audit.json"
    save_scenario_coupling_report(audit, path)
    document = _strict(path.read_text(encoding="utf-8"))
    assert isinstance(document, dict)
    assert document["metadata"]["max_abs_current_deviation_MA"] is None
