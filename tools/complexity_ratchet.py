# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — cyclomatic complexity ratchet.

"""No-increase ratchet for the cyclomatic complexity of the functions in ``src``.

ruff's C901 rule measures the complexity. ``tools/complexity_ceiling.json``
records every function above the limit of 10 with its measured value. The check
fails when

- a function above the limit is not in the ledger;
- a function is above its recorded value;
- an entry is stale: its function is gone, or measures less than recorded.

The ledger therefore equals the measurement, and the debt in it only falls.
``--write`` lowers and removes entries, and refuses to raise or add one.

The key of a function is its path and qualified name, for example
``src/pkg/mod.py::Class.method``. Two functions above the limit with the same key
are refused, because one of them could hide behind the other.

Another ruff release can count differently, so the ledger names the release that
measured it, and no other release is compared with it. The change that moves the
ruff pin runs ``--remeasure``, which lists every value that moved and is refused
while the release is the same. An entry raised by hand looks like a measured one:
reviewers see it in the difference of the ledger.

The repository's ruff settings, ``noqa`` comments and ``RUFF_*`` variables do not
apply to the measurement.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEDGER = Path("tools/complexity_ceiling.json")
LIMIT = 10
_FINDING = re.compile(r"`(?P<name>[^`]+)` is too complex \((?P<value>\d+) > \d+\)")
_MEASURE = (
    "check",
    "src",
    "--isolated",
    "--ignore-noqa",
    "--no-respect-gitignore",
    "--no-cache",
    "--exit-zero",
    "--select=C901",
    f"--config=lint.mccabe.max-complexity={LIMIT}",
    "--config=exclude=[]",
    "--output-format=json",
)


class RatchetError(Exception):
    """The complexity cannot be measured or compared."""


@dataclass(frozen=True)
class Ledger:
    """The functions above the limit, as one ruff release measured them.

    Attributes
    ----------
    ruff : str
        The ruff release.
    ceilings : dict[str, int]
        The complexity of each function above the limit, by path and name.
    """

    ruff: str
    ceilings: dict[str, int]

    def render(self) -> str:
        """Return the one accepted text of the ledger file."""
        content = {"ceilings": self.ceilings, "limit": LIMIT, "ruff": self.ruff}
        text = json.dumps(content, ensure_ascii=False, indent=2, sort_keys=True)
        return f"{text}\n"


def _ruff(root: Path, *arguments: str) -> str:
    """Return the output of this interpreter's ruff, without ``RUFF_*`` variables."""
    environment = {k: v for k, v in os.environ.items() if not k.startswith("RUFF_")}
    done = subprocess.run(
        [sys.executable, "-m", "ruff", *arguments],
        cwd=root,
        env=environment,
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    if done.returncode != 0:
        raise RatchetError(f"ruff failed: {done.stderr.strip()}")
    return done.stdout


def _qualified_names(source: bytes) -> dict[tuple[int, str], str]:
    """Return the qualified name of each function by its line and plain name."""
    names: dict[tuple[int, str], str] = {}

    def visit(node: ast.AST, prefix: str) -> None:
        """Record the functions below a node, whose names start with a prefix."""
        for child in ast.iter_child_nodes(node):
            inner = prefix
            if isinstance(child, ast.ClassDef):
                inner = f"{prefix}{child.name}."
            elif isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                names[child.lineno, child.name] = f"{prefix}{child.name}"
                inner = f"{prefix}{child.name}.<locals>."
            visit(child, inner)

    visit(ast.parse(source), "")
    return names


def measure(root: Path) -> Ledger:
    """Measure every function under ``src`` that is above the limit.

    Parameters
    ----------
    root : Path
        The repository.

    Returns
    -------
    Ledger
        The ruff release and the measured functions.

    Raises
    ------
    RatchetError
        If there is no ``src``, ruff fails, a file does not parse, or a function
        has no unique key.
    """
    root = root.resolve()
    if not (root / "src").is_dir():
        raise RatchetError(f"{root} has no src directory")
    release = _ruff(root, "--version").split()[-1]
    ceilings: dict[str, int] = {}
    sources: dict[Path, dict[tuple[int, str], str]] = {}
    for finding in json.loads(_ruff(root, *_MEASURE)):
        path = Path(finding["filename"])
        line = finding["location"]["row"]
        place = f"{path.relative_to(root).as_posix()}:{line}"
        measured = _FINDING.fullmatch(finding["message"])
        if measured is None:
            raise RatchetError(f"{place}: {finding['message']}")
        if path not in sources:
            try:
                sources[path] = _qualified_names(path.read_bytes())
            except SyntaxError as exc:
                raise RatchetError(f"{place}: Python cannot read it: {exc}") from exc
        name = sources[path].get((line, measured["name"]))
        if name is None:
            raise RatchetError(f"{place}: put `{measured['name']}` on the line of def")
        key = f"{path.relative_to(root).as_posix()}::{name}"
        if key in ceilings:
            raise RatchetError(f"{key} names two functions above {LIMIT}; rename one")
        ceilings[key] = int(measured["value"])
    return Ledger(release, ceilings)


def load(path: Path) -> Ledger:
    """Read the ledger file.

    Parameters
    ----------
    path : Path
        The ledger file.

    Returns
    -------
    Ledger
        The recorded functions.

    Raises
    ------
    RatchetError
        If the file is absent, or is not exactly what this tool writes.
    """
    try:
        text = path.read_text(encoding="utf-8")
        content = json.loads(text)
        ledger = Ledger(content["ruff"], content["ceilings"])
        intact = ledger.render() == text and all(
            type(value) is int and value > LIMIT for value in ledger.ceilings.values()
        )
    except (OSError, ValueError, LookupError, TypeError, AttributeError) as exc:
        raise RatchetError(f"cannot read {path}: {exc!r}") from exc
    if not intact:
        raise RatchetError(f"{path} is not as this tool writes it")
    return ledger


def compare(recorded: Ledger, measured: Ledger) -> tuple[list[str], list[str]]:
    """Return what grew and what is stale.

    Parameters
    ----------
    recorded : Ledger
        The ledger file.
    measured : Ledger
        The measurement of the same ruff release.

    Returns
    -------
    tuple[list[str], list[str]]
        One line for each new or grown function, and one for each stale entry.

    Raises
    ------
    RatchetError
        If two ruff releases measured them.
    """
    if recorded.ruff != measured.ruff:
        raise RatchetError(
            f"the ledger is from ruff {recorded.ruff} and this is ruff "
            f"{measured.ruff}; the change that moves the pin runs --remeasure"
        )
    grown = [
        f"{key}: {value}, allowed {recorded.ceilings.get(key, LIMIT)}"
        for key, value in sorted(measured.ceilings.items())
        if value > recorded.ceilings.get(key, LIMIT)
    ]
    stale = [
        f"{key}: recorded {value}, now {measured.ceilings.get(key, f'at most {LIMIT}')}"
        for key, value in sorted(recorded.ceilings.items())
        if value > measured.ceilings.get(key, LIMIT)
    ]
    return grown, stale


def _remeasure(path: Path, measured: Ledger) -> None:
    """Write the measurement of a new ruff release and list what moved."""
    recorded = load(path) if path.exists() else Ledger("", {})
    if recorded.ruff == measured.ruff:
        raise RatchetError(f"the ledger is from ruff {measured.ruff} already")
    path.write_bytes(measured.render().encode())
    for key in sorted(recorded.ceilings.keys() | measured.ceilings.keys()):
        old, new = recorded.ceilings.get(key), measured.ceilings.get(key)
        if old != new:
            print(f"{key}: {old} -> {new}")


def run(root: Path, *, write: bool = False, remeasure: bool = False) -> bool:
    """Check the ledger of a repository, or rewrite it.

    Parameters
    ----------
    root : Path
        The repository.
    write : bool
        Lower and remove stale entries.
    remeasure : bool
        Record the measurement of a new ruff release.

    Returns
    -------
    bool
        Whether the ledger now equals the measurement.

    Raises
    ------
    RatchetError
        If the complexity cannot be measured or compared.
    """
    path = root / LEDGER
    measured = measure(root)
    if remeasure:
        _remeasure(path, measured)
        return True
    grown, stale = compare(load(path), measured)
    for line in grown:
        print(f"too complex: {line}", file=sys.stderr)
    if grown:
        return False
    if write:
        path.write_bytes(measured.render().encode())
        return True
    for line in stale:
        print(f"stale, run with --write: {line}", file=sys.stderr)
    return not stale


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line.

    Parameters
    ----------
    argv : Sequence[str] | None
        The arguments; ``None`` reads ``sys.argv``.

    Returns
    -------
    int
        0 when the ledger equals the measurement, else 1.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=ROOT, help="the repository")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="lower and remove stale entries")
    mode.add_argument("--remeasure", action="store_true", help="record another ruff release")
    options = parser.parse_args(argv)
    try:
        passed = run(options.root, write=options.write, remeasure=options.remeasure)
    except RatchetError as exc:
        print(f"complexity ratchet: {exc}", file=sys.stderr)
        return 1
    print(f"complexity ratchet: {'ok' if passed else 'failed'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
