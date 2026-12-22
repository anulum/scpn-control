# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — tests of the cyclomatic complexity ratchet.

"""The complexity ratchet on small source trees, measured by the real ruff."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import venv
from pathlib import Path
from typing import Any

import pytest
import yaml

from tools import complexity_ratchet as ratchet
from tools import preflight

ROOT = Path(__file__).resolve().parents[1]
KEY = "src/mod.py::f"


def _function(name: str, complexity: int, indent: str = "", head: str = "def") -> str:
    """Return a function with the given complexity."""
    branches = f"{indent}    if x: pass\n" * (complexity - 1)
    return f"{indent}{head} {name}(x):\n{branches}{indent}    return x\n"


def _write(root: Path, text: str, name: str = "src/mod.py") -> None:
    """Write one source file of the tree."""
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode())


def _ledger(root: Path, ceilings: dict[str, int], /, **changes: Any) -> Path:
    """Write a ledger from this interpreter's ruff, with the given changes."""
    done = subprocess.run(
        [sys.executable, "-m", "ruff", "--version"],
        capture_output=True,
        encoding="utf-8",
        check=True,
    )
    content = {
        "ceilings": ceilings,
        "limit": 10,
        "ruff": done.stdout.split()[-1],
        **changes,
    }
    path = root / "tools" / "complexity_ceiling.json"
    path.parent.mkdir(exist_ok=True)
    path.write_bytes((json.dumps(content, indent=2, sort_keys=True) + "\n").encode())
    return path


def _run(root: Path, *options: str) -> int:
    """Run the command line on a tree."""
    return ratchet.main(["--root", str(root), *options])


def test_the_repository_holds_its_ledger() -> None:
    """The committed ledger equals the measurement of this tree."""
    assert _run(ROOT) == 0
    assert len(ratchet.load(ROOT / ratchet.LEDGER).ceilings) > 0


@pytest.mark.parametrize(
    ("measured", "recorded", "code", "message"),
    [
        (10, {}, 0, ""),
        (11, {}, 1, f"too complex: {KEY}: 11, allowed 10\n"),
        (12, {KEY: 12}, 0, ""),
        (13, {KEY: 12}, 1, f"too complex: {KEY}: 13, allowed 12\n"),
        (11, {KEY: 12}, 1, f"stale, run with --write: {KEY}: recorded 12, now 11\n"),
        (
            10,
            {KEY: 12},
            1,
            f"stale, run with --write: {KEY}: recorded 12, now at most 10\n",
        ),
    ],
)
def test_the_ledger_must_equal_the_measurement(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    measured: int,
    recorded: dict[str, int],
    code: int,
    message: str,
) -> None:
    """New debt, growth and stale entries fail; an exact ledger passes."""
    _write(tmp_path, _function("f", measured))
    path = _ledger(tmp_path, recorded)
    before = path.read_bytes()
    assert _run(tmp_path) == code
    assert capsys.readouterr().err == message
    assert path.read_bytes() == before


def test_write_lowers_and_removes(tmp_path: Path) -> None:
    """``--write`` brings stale entries down to the measurement."""
    _write(tmp_path, _function("f", 12) + _function("g", 11))
    path = _ledger(tmp_path, {KEY: 15, "src/mod.py::g": 11, "src/gone.py::h": 20})
    assert _run(tmp_path, "--write") == 0
    assert ratchet.load(path).ceilings == {KEY: 12, "src/mod.py::g": 11}
    assert _run(tmp_path) == 0


@pytest.mark.parametrize("recorded", [{}, {KEY: 11}])
def test_write_refuses_to_add_or_raise(tmp_path: Path, recorded: dict[str, int]) -> None:
    """``--write`` leaves the whole ledger alone when anything is new or grew."""
    _write(tmp_path, _function("f", 12))
    path = _ledger(tmp_path, {**recorded, "src/gone.py::h": 20})
    before = path.read_bytes()
    assert _run(tmp_path, "--write") == 1
    assert path.read_bytes() == before


def test_a_key_is_the_qualified_name(tmp_path: Path) -> None:
    """Classes and enclosing functions are in the key, and lines are not."""
    text = (
        f"class A:\n{_function('f', 11, '    ')}"
        f"class B:\n    if True:\n{_function('f', 12, '        ', 'async def')}"
        f"def outer():\n{_function('f', 13, '    ')}    return f\n"
        f"@property\n{_function('f', 14)}"
    )
    expected = {
        "src/mod.py::A.f": 11,
        "src/mod.py::B.f": 12,
        "src/mod.py::outer": 14,  # ruff adds the inner function to the outer one
        "src/mod.py::outer.<locals>.f": 13,
        KEY: 14,
    }
    _write(tmp_path, text)
    assert ratchet.measure(tmp_path).ceilings == expected
    _write(tmp_path, f"import os\n\n{_function('new', 2)}{text}")
    assert ratchet.measure(tmp_path).ceilings == expected


def test_nothing_hides_a_function(tmp_path: Path) -> None:
    """Comments, settings, ignore files and directory names do not apply."""
    text = _function("f", 11).replace("(x):", "(x):  # noqa: C901", 1)
    _write(tmp_path, f"# ruff: noqa\n{text}")
    _write(tmp_path, _function("f", 11), "src/build/venv/mod.py")
    settings = '[tool.ruff.lint.per-file-ignores]\n"src/**" = ["C901"]\n'
    _write(tmp_path, f'[tool.ruff]\nexclude = ["src"]\n{settings}', "pyproject.toml")
    _write(tmp_path, "src/\n", ".gitignore")
    git = shutil.which("git")
    assert git is not None
    subprocess.run([git, "init", "-q", str(tmp_path)], check=True)
    assert ratchet.measure(tmp_path).ceilings == {
        KEY: 11,
        "src/build/venv/mod.py::f": 11,
    }


def test_ruff_variables_do_not_apply(tmp_path: Path) -> None:
    """An output file named in the environment does not empty the measurement."""
    _write(tmp_path, _function("f", 11))
    _ledger(tmp_path, {})
    tool = ROOT / "tools" / "complexity_ratchet.py"
    done = subprocess.run(
        [sys.executable, str(tool), "--root", str(tmp_path)],
        env={**os.environ, "RUFF_OUTPUT_FILE": str(tmp_path / "out.json")},
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    assert (done.returncode, done.stderr) == (
        1,
        f"too complex: {KEY}: 11, allowed 10\n",
    )


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (_function("f", 11) + _function("f", 12), f"{KEY} names two functions above"),
        (_function("\\\nf", 11), "src/mod.py:2: put `f` on the line of def"),
        ("def f(:\n", "src/mod.py:1: Expected a parameter"),
        (
            f"# coding: unknown\n{_function('f', 11)}",
            "src/mod.py:2: Python cannot read it: unknown encoding",
        ),
    ],
)
def test_a_function_without_a_clear_key_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], text: str, message: str
) -> None:
    """Redefinitions, split definitions and unparsable files stop the check."""
    _write(tmp_path, text)
    _ledger(tmp_path, {KEY: 12})
    assert _run(tmp_path) == 1
    assert capsys.readouterr().err.startswith(f"complexity ratchet: {message}")


def test_a_tree_without_src_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Ruff alone would report no finding for a missing directory."""
    _ledger(tmp_path, {})
    assert _run(tmp_path) == 1
    assert "has no src directory" in capsys.readouterr().err


def test_an_interpreter_without_ruff_is_refused(tmp_path: Path) -> None:
    """A real environment without ruff fails with ruff's name in the message."""
    _write(tmp_path, _function("f", 2))
    _ledger(tmp_path, {})
    venv.create(tmp_path / "bare", symlinks=sys.platform != "win32")
    folder = "Scripts" if sys.platform == "win32" else "bin"
    tool = ROOT / "tools" / "complexity_ratchet.py"
    done = subprocess.run(
        [tmp_path / "bare" / folder / "python", "-I", tool, "--root", tmp_path],
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    assert done.returncode == 1
    assert re.match(r"complexity ratchet: ruff failed: .*No module named", done.stderr)


def test_another_ruff_release_needs_a_new_measurement(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Only ``--remeasure`` crosses releases, and it lists what moved."""
    _write(tmp_path, _function("f", 12) + _function("g", 11))
    old = {KEY: 11, "src/mod.py::g": 11, "src/mod.py::h": 14}
    path = _ledger(tmp_path, old, ruff="0.1.0")
    before = path.read_bytes()
    for options in ([], ["--write"]):
        assert _run(tmp_path, *options) == 1
        assert "the ledger is from ruff 0.1.0" in capsys.readouterr().err
        assert path.read_bytes() == before
    assert _run(tmp_path, "--remeasure") == 0
    moved = f"{KEY}: 11 -> 12\nsrc/mod.py::h: 14 -> None\ncomplexity ratchet: ok\n"
    assert capsys.readouterr().out == moved
    assert _run(tmp_path) == 0


def test_the_same_ruff_release_is_not_measured_again(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """``--remeasure`` cannot be used to raise a value under one release."""
    _write(tmp_path, _function("f", 12))
    path = _ledger(tmp_path, {KEY: 11})
    before = path.read_bytes()
    assert _run(tmp_path, "--remeasure") == 1
    assert "already" in capsys.readouterr().err
    assert path.read_bytes() == before


def test_the_first_measurement_creates_the_ledger(tmp_path: Path) -> None:
    """A repository without a ledger gets one, and passes with it."""
    _write(tmp_path, _function("f", 12))
    path = _ledger(tmp_path, {})
    path.unlink()
    assert _run(tmp_path) == 1
    assert _run(tmp_path, "--remeasure") == 0
    assert ratchet.load(path).ceilings == {KEY: 12}


@pytest.mark.parametrize(
    "changes",
    [
        {"limit": 15},
        {"extra": 1},
        {"ceilings": {KEY: 10}},
        {"ceilings": {KEY: "12"}},
        {"ceilings": {KEY: 12.0}},
        {"ceilings": [KEY]},
        {"ceilings": None},
    ],
)
def test_a_ledger_of_another_form_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], changes: dict[str, Any]
) -> None:
    """The limit, the keys and the value types are fixed."""
    _write(tmp_path, _function("f", 12))
    _ledger(tmp_path, {KEY: 12}, **changes)
    assert _run(tmp_path) == 1
    assert "complexity_ceiling.json" in capsys.readouterr().err


@pytest.mark.parametrize("text", ["", "[]", "{}", '{"ruff": "1", "ceilings": {}}'])
def test_a_ledger_of_another_text_is_refused(tmp_path: Path, text: str) -> None:
    """Only the text that the tool writes is read."""
    _write(tmp_path, _function("f", 2))
    path = _ledger(tmp_path, {})
    path.write_bytes(text.encode())
    assert _run(tmp_path) == 1


def test_the_lint_job_the_commit_hook_and_the_preflight_run_it() -> None:
    """All three run the plain check, with the ruff release of the ledger installed."""
    path = ROOT / ".github" / "workflows" / "ci-static-governance.yml"
    jobs = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]
    command = "python tools/complexity_ratchet.py"
    assert command in [step.get("run") for step in jobs["python-lint"]["steps"]]
    text = (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    hooks = [hook for repo in yaml.safe_load(text)["repos"] for hook in repo["hooks"]]
    (hook,) = [hook for hook in hooks if hook["id"] == "complexity-ratchet"]
    assert (hook["entry"], hook["pass_filenames"]) == (command, False)
    (gate,) = [gate for gate in preflight.GATES if gate[0] == "complexity-ratchet"]
    assert gate[1][1:] == ["tools/complexity_ratchet.py"]
    release = ratchet.load(ROOT / ratchet.LEDGER).ruff
    lock = (ROOT / "requirements" / "ci-lint.txt").read_text(encoding="utf-8")
    assert f"\nruff=={release} \\\n" in lock
