# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Documented command tests

"""Every command that a reader can copy names something that exists.

``pip`` only warns about an extra that a distribution does not have and installs
the rest, so a wrong name goes unnoticed until something is missing. A test
cannot ask the package index: a new name fails here until it is looked up there
and recorded below.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tomllib
from collections.abc import Iterable
from pathlib import Path

from scpn_control.cli import main

ROOT = Path(__file__).resolve().parents[1]

#: Distributions and foreign extras that the install commands name, besides the
#: package itself. Each was looked up on 2026-12-27: the index answered 200 for
#: ``https://pypi.org/pypi/<name>/json`` and listed the extra.
ON_THE_INDEX = frozenset(
    {
        "build",
        "click",
        "gymnasium",
        "h5py",
        "hypothesis",
        "jax",
        "jax[cuda12]",
        "jax[cuda13]",
        "jaxlib",
        "jupyter",
        "matplotlib",
        "maturin",
        "nbconvert",
        "numpy",
        "pip",
        "pytest",
        "scipy",
        "stable-baselines3",
        "streamlit",
        "torax",
        "twine",
        "websockets",
    }
)

#: Records of what was released or measured, and tests that quote the workflows.
_NOT_FOR_READERS = (
    "CHANGELOG.md",
    "docs/changelog.md",
    "docs/release_notes_",
    "native_tests/",
    "tests/",
    "validation/reports/",
)

# A word may stand in quotation marks. The command ends where the text goes on:
# at a closing mark or bracket, a comment, or the next command of the shell.
_WORD = r"""(?:"[^"\n]+"|'[^'\n]+'|[\w./-][^\s"'`#&|;()]*)"""
_INSTALL = re.compile(rf"pip install((?:[ ]+{_WORD})+)")
_OPTIONS_WITH_A_VALUE = frozenset({"-c", "-f", "-i", "-r"})
_REQUIREMENT = re.compile(
    r"(?P<what>(?P<name>[A-Za-z0-9][\w.-]*|\.)(?:\[(?P<extras>[\w,-]+)\])?)(?:[<>=!~]=?[\w.*{}]+)?"
)
_CODE = re.compile(r"^ *```.*?^ *```|`[^`\n]+`", re.MULTILINE | re.DOTALL)
_SCRIPT = re.compile(r"""\b(?:python3?|pytest|streamlit run)(?: |", ")((?:[\w.-]+/)+[\w.-]+\.py)\b""")
_SUBCOMMAND = re.compile(r"(?:^ *|`|\$ |&& )scpn-control ([a-z][a-z-]*)", re.MULTILINE)
_STREAM_SERVER = re.compile(r"(?:scpn-control live|-m scpn_control\.phase\.ws_phase_stream)\b(?:\\\n|[^`\n])*")


def _public_files(*patterns: str) -> list[Path]:
    """Return the tracked files that a reader sees."""
    git = shutil.which("git")
    assert git is not None
    listing = subprocess.run(
        [git, "-C", str(ROOT), "ls-files", "-z", *patterns],
        check=True,
        stdout=subprocess.PIPE,
    ).stdout.decode("utf-8")
    return [ROOT / name for name in listing.split("\0") if name and not name.startswith(_NOT_FOR_READERS)]


def _install_words() -> Iterable[tuple[str, str, str]]:
    """Yield the option, the word and the place of each word that ``pip install`` takes."""
    for path in _public_files("*.md", "*.py"):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for command in _INSTALL.findall(line):
                option = ""
                for word in re.findall(_WORD, command):
                    if word.startswith("-"):
                        option = word
                    else:
                        yield option, word, f"{path.relative_to(ROOT).as_posix()}:{number}"
                        option = ""


def _named_in_code(pattern: re.Pattern[str]) -> dict[str, set[str]]:
    """Return what a pattern finds in the code of the pages, with the pages."""
    found: dict[str, set[str]] = {}
    for page in _public_files("*.md"):
        for code in _CODE.findall(page.read_text(encoding="utf-8")):
            for name in pattern.findall(code):
                found.setdefault(name, set()).add(page.relative_to(ROOT).as_posix())
    return found


def test_each_install_command_names_a_recorded_distribution_and_an_extra_that_exists() -> None:
    """The record holds every foreign name and no name that has gone."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    foreign = set()
    for option, word, place in _install_words():
        if option in _OPTIONS_WITH_A_VALUE:
            assert option != "-r" or (ROOT / word).is_file(), (word, place)
            continue
        requirement = _REQUIREMENT.fullmatch(word.strip("\"'"))
        assert requirement, (word, place)
        if requirement["name"] not in {".", project["name"]}:
            foreign.add(requirement["what"])
        elif requirement["extras"]:
            assert set(requirement["extras"].split(",")) <= set(project["optional-dependencies"]), (word, place)
    assert foreign == ON_THE_INDEX


def test_a_version_bound_stands_in_quotation_marks() -> None:
    """Without them the shell takes ``>`` for a file and drops the bound."""
    assert [
        (word, place) for _, word, place in _install_words() if word[0] not in "\"'" and set(word) & set("<>")
    ] == []


def test_each_script_of_the_repository_that_a_page_runs_is_there() -> None:
    """A page does not run a script that has gone or was never written."""
    scripts = _named_in_code(_SCRIPT)
    assert "examples/quickstart.py" in scripts
    assert {script: pages for script, pages in scripts.items() if not (ROOT / script).is_file()} == {}


def test_each_subcommand_that_a_page_runs_belongs_to_the_command_line() -> None:
    """The command line itself answers which subcommands it has."""
    subcommands = _named_in_code(_SUBCOMMAND)
    assert "demo" in subcommands
    assert {name: pages for name, pages in subcommands.items() if name not in main.commands} == {}


def test_a_page_that_starts_the_stream_server_says_how_its_key_is_entered() -> None:
    """The server ends at once without a key, unless its command says that it takes none."""
    servers = _named_in_code(_STREAM_SERVER)
    pages = set().union(*(pages for command, pages in servers.items() if "--allow-unauthenticated" not in command))
    assert "README.md" in pages
    entered = "read -rs SCPN_PHASE_WS_API_KEY && export SCPN_PHASE_WS_API_KEY\n"
    assert {page for page in pages if entered not in (ROOT / page).read_text(encoding="utf-8")} == set()
