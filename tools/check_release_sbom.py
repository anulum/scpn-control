#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Release SBOM guard.

"""Fail a release whose SBOM does not describe the package and its dependencies.

The SBOM must name the package and version of ``pyproject.toml`` as its root and
list exactly the packages of the runtime lock, each once and in the locked version.
The lock serves several Python versions; the pins of the running interpreter count.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parent.parent
_PIN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*==[^\\\n]+", re.MULTILINE)


def canonical_name(name: str) -> str:
    """Return the normalised form of a distribution name (PEP 503)."""
    return re.sub(r"[-_.]+", "-", name).lower()


def locked_versions(lock: str) -> dict[str, str]:
    """Return the versions that a pip requirements lock pins for this interpreter."""
    pins = [Requirement(line) for line in _PIN.findall(lock)]
    return {
        canonical_name(pin.name): next(iter(pin.specifier)).version
        for pin in pins
        if pin.marker is None or pin.marker.evaluate()
    }


def sbom_problems(sbom: object, locked: dict[str, str], name: str, version: str) -> list[str]:
    """Return every difference between a CycloneDX document and the lock.

    Parameters
    ----------
    sbom : object
        The decoded CycloneDX JSON document.
    locked : dict[str, str]
        Canonical package names and versions of the runtime lock.
    name, version : str
        The released package, which must be the root component.

    Returns
    -------
    list[str]
        One sentence for each difference; empty when the SBOM is right.
    """
    if not isinstance(sbom, dict) or sbom.get("bomFormat") != "CycloneDX":
        return ["the file is not a CycloneDX document"]
    metadata = sbom.get("metadata")
    root = metadata.get("component") if isinstance(metadata, dict) else None
    problems = []
    if (
        not isinstance(root, dict)
        or canonical_name(str(root.get("name"))) != canonical_name(name)
        or root.get("version") != version
    ):
        problems.append(f"the root component is not {name} {version}")
    components = sbom.get("components")
    if not isinstance(components, list) or not all(isinstance(item, dict) for item in components):
        return [*problems, "the document has no list of components"]
    listed = [(canonical_name(str(item.get("name"))), str(item.get("version"))) for item in components]
    for package, count in sorted(Counter(package for package, _ in listed).items()):
        if count > 1:
            problems.append(f"{package} is listed {count} times")
        if package not in locked:
            problems.append(f"{package} is not in the runtime lock")
    found = dict(listed)
    for package, wanted in sorted(locked.items()):
        if package not in found:
            problems.append(f"{package} {wanted} is missing")
        elif found[package] != wanted:
            problems.append(f"{package} is {found[package]}, the lock has {wanted}")
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    """Compare one SBOM with one lock and return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("sbom", type=Path)
    parser.add_argument("lock", type=Path)
    parser.add_argument("--pyproject", type=Path, default=ROOT / "pyproject.toml")
    chosen = parser.parse_args(argv)
    try:
        sbom = json.loads(chosen.sbom.read_text(encoding="utf-8"))
        locked = locked_versions(chosen.lock.read_text(encoding="utf-8"))
        project = tomllib.loads(chosen.pyproject.read_text(encoding="utf-8"))["project"]
        name, version = str(project["name"]), str(project["version"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"FAIL: an input cannot be read ({type(error).__name__})")
        return 1
    if not locked:
        print(f"FAIL: {chosen.lock.name} pins no package")
        return 1
    problems = sbom_problems(sbom, locked, name, version)
    for problem in problems:
        print(f"FAIL: {problem}")
    if problems:
        return 1
    print(f"OK: the SBOM lists {name} {version} and its {len(locked)} locked packages")
    return 0


if __name__ == "__main__":
    sys.exit(main())
