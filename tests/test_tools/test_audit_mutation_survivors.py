# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Mutation survivor gate contract tests.

"""Tests for the mutation survivor ceiling gate that need no mutation tool.

The real tool runs only in the mutation workflow, which starts with
``--self-check``. These tests drive the gate's policy, comparison, update and
self-check logic through an injected measurement, so they run in every test
shard without installing the tool.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from tools import audit_mutation_survivors as gate

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
MODULE_SOURCE = "def step(value):\n    return value + 1\n"


def _git(repo: Path, *arguments: str) -> str:
    """Run Git in ``repo`` with a fixed test identity and return its output."""
    completed = subprocess.run(
        ["git", "-c", "user.name=gate-test", "-c", "user.email=gate-test@localhost", *arguments],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    return completed.stdout


def _row(name: str = "step", **changes: object) -> dict[str, object]:
    """Return a valid ceiling target row with ``changes`` applied."""
    row: dict[str, object] = {
        "name": name,
        "module": "src/pkg/step.py",
        "runner": "tools/run_step.sh",
        "source_sha256": hashlib.sha256(MODULE_SOURCE.encode()).hexdigest(),
        "mutants": 4,
        "survived": 1,
        "timeout": 0,
    }
    row.update(changes)
    return row


def _document(**changes: object) -> dict[str, object]:
    """Return a valid ceiling document with ``changes`` applied."""
    document: dict[str, object] = {
        "schema": gate.SCHEMA,
        "release": "2.5.1",
        "targets": [_row()],
        "history": [],
    }
    document.update(changes)
    return document


def _toml_scalar(value: object) -> str:
    """Return a TOML literal for a test value, including deliberately invalid shapes."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_scalar(item) for item in value) + "]"
    raise TypeError(f"no TOML literal for {value!r}")


def _toml(document: dict[str, object]) -> str:
    """Serialise a test ceiling document; non-empty lists of tables become arrays of tables."""
    lines: list[str] = []
    tables: list[tuple[str, object]] = []
    for key, value in document.items():
        is_rows = isinstance(value, list) and bool(value) and all(isinstance(item, dict) for item in value)
        if is_rows or isinstance(value, dict):
            tables.append((key, value))
        else:
            lines.append(f"{key} = {_toml_scalar(value)}")
    for key, value in tables:
        if isinstance(value, dict):
            lines += ["", f"[{key}]", *(f"{name} = {_toml_scalar(item)}" for name, item in value.items())]
            continue
        for row in value if isinstance(value, list) else []:
            lines += ["", f"[[{key}]]", *(f"{name} = {_toml_scalar(item)}" for name, item in row.items())]
    return "\n".join(lines) + "\n"


def _repository(tmp_path: Path, document: dict[str, object] | None = None) -> Path:
    """Create a committed repository with one target, its runner, pin and ceiling."""
    repo = tmp_path / "repo"
    (repo / "src" / "pkg").mkdir(parents=True)
    (repo / "tools").mkdir()
    (repo / "requirements").mkdir()
    (repo / "src" / "pkg" / "step.py").write_text(MODULE_SOURCE, encoding="utf-8")
    (repo / "tools" / "run_step.sh").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    (repo / "requirements" / "ci-mutation.txt").write_text(
        "mutmut==2.5.1 \\\n    --hash=sha256:" + "0" * 64 + "\n", encoding="utf-8"
    )
    gate_policy = repo / gate.DEFAULT_POLICY
    gate_policy.write_text(_toml(document or _document()), encoding="utf-8")
    _git(repo, "init", "--quiet")
    _git(repo, "add", ".")
    _git(repo, "commit", "--quiet", "-m", "fixture")
    return repo


def _statuses(**counts: int) -> dict[str, list[str]]:
    """Return mutant identifiers per status for the given counts."""
    statuses: dict[str, list[str]] = {status: [] for status in gate.STATUSES}
    number = 0
    for status, count in counts.items():
        for _ in range(count):
            number += 1
            statuses[status].append(str(number))
    return statuses


def _fake(**counts: int) -> gate.Measure:
    """Return a measurement that reports ``counts`` for every target."""

    def measure(tree: Path, target: gate.Target, interpreter: Path, limit: float) -> dict[str, list[str]]:
        """Report the fixed counts after checking the exported module exists."""
        assert (tree / target.module).is_file()
        assert limit > 0
        return _statuses(**counts)

    return measure


@pytest.fixture()
def pinned(monkeypatch: pytest.MonkeyPatch) -> None:
    """Report the pinned release as installed, as in the mutation workflow."""
    monkeypatch.setattr(gate, "installed_release", lambda distribution=gate.DISTRIBUTION: "2.5.1")


# --- the repository's own records ------------------------------------------------------------


def test_repository_ceiling_names_existing_modules_and_executable_runners() -> None:
    """Every recorded target exists, and Git records each runner as executable."""
    ceiling = gate.load_ceiling(REPOSITORY_ROOT / gate.DEFAULT_POLICY)
    assert ceiling.release == gate.pinned_release(REPOSITORY_ROOT)
    assert {target.name for target in ceiling.targets} == {
        "pid-controller",
        "volt-second-core",
        "halo-current-model",
    }
    for target in ceiling.targets:
        assert (REPOSITORY_ROOT / target.module).is_file()
        runner = REPOSITORY_ROOT / target.runner
        assert runner.read_text(encoding="utf-8").startswith("#!/usr/bin/env bash\n")
        mode = subprocess.run(
            ["git", "ls-files", "--stage", "--", target.runner],
            cwd=REPOSITORY_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()[0]
        assert mode == "100755", target.runner
        assert target.mutants > 0
        assert target.survived + target.timeout <= target.mutants


def test_repository_pin_is_hash_locked() -> None:
    """The mutation lock pins mutmut by version and hash."""
    lock = (REPOSITORY_ROOT / gate.PIN_FILE).read_text(encoding="utf-8")
    assert gate.pinned_release(REPOSITORY_ROOT) == "2.5.1"
    assert "--hash=sha256:" in lock.split("mutmut==2.5.1", 1)[1].split("\n", 2)[1]


# --- ceiling parsing -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("document", "message"),
    [
        ({"release": "2.5.1"}, "unsupported mutation survivor ceiling schema"),
        (_document(schema="other"), "unsupported mutation survivor ceiling schema"),
        (_document(release="2.5"), "must record the mutmut release"),
        (_document(targets={}), "targets must be a non-empty array of tables"),
        (_document(targets=[]), "targets must be a non-empty array of tables"),
        (_document(targets=[1]), "targets must be a non-empty array of tables"),
        (_document(targets=[_row(name="Upper")]), "needs a lower-case name"),
        (_document(targets=[_row(), _row()]), "recorded twice"),
        (_document(targets=[_row(source_sha256="abc")]), "needs the digest of its source"),
        (_document(targets=[_row(module="")]), "needs a non-empty module"),
        (_document(targets=[_row(module="/abs/step.py")]), "must stay inside the repository"),
        (_document(targets=[_row(runner="../run.sh")]), "must stay inside the repository"),
        (_document(targets=[_row(mutants=-1)]), "mutants must be a non-negative integer"),
        (_document(targets=[_row(survived=True)]), "survived must be a non-negative integer"),
        (_document(targets=[_row(mutants=1, survived=1, timeout=1)]), "exceed its mutants"),
        (_document(history={}), "history must be an array of tables"),
    ],
)
def test_invalid_ceilings_are_refused(tmp_path: Path, document: Any, message: str) -> None:
    """A malformed ceiling is refused with a message that names the problem."""
    path = tmp_path / "ceiling.toml"
    path.write_text(_toml(document), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        gate.load_ceiling(path)


@pytest.mark.parametrize(
    "module",
    [
        "/abs/step.py",
        "C:/abs/step.py",
        "C:step.py",
        "\\\\server\\share\\step.py",
        "src\\pkg\\step.py",
        "src/../step.py",
    ],
)
def test_module_paths_outside_the_repository_are_refused_on_every_platform(tmp_path: Path, module: str) -> None:
    """POSIX and Windows absolute paths, drives, backslashes and parent segments are all refused."""
    path = tmp_path / "ceiling.toml"
    path.write_text(_toml(_document(targets=[_row(module=module)])), encoding="utf-8")
    with pytest.raises(ValueError, match="must stay inside the repository"):
        gate.load_ceiling(path)


def test_a_ceiling_that_is_not_toml_is_refused(tmp_path: Path) -> None:
    """A file that does not parse as TOML is a gate error, not a crash."""
    path = tmp_path / "ceiling.toml"
    path.write_text("schema = = 1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        gate.load_ceiling(path)


def test_written_ceiling_reads_back_unchanged_and_keeps_its_header(tmp_path: Path) -> None:
    """Writing keeps every field and the file's leading comment block, and ends in a newline."""
    path = tmp_path / "ceiling.toml"
    header = "# SPDX-License-Identifier: AGPL-3.0-or-later\n# SCPN Control — test ceiling\n"
    path.write_text(header + "\n" + _toml(_document(history=[{"name": "old", "mutants": 3}])), encoding="utf-8")
    ceiling = gate.load_ceiling(path)
    gate.write_ceiling(path, ceiling)
    text = path.read_text(encoding="utf-8")
    assert text.startswith(header + "\n")
    assert text.endswith("\n")
    assert gate.load_ceiling(path) == ceiling
    fresh = tmp_path / "fresh.toml"
    gate.write_ceiling(fresh, ceiling)
    assert fresh.read_text(encoding="utf-8").startswith('schema = "mutation_survivor_ceiling_v1"\n')


@pytest.mark.parametrize(
    ("history", "message"),
    [
        ({"bad key": "x"}, "bare TOML keys"),
        ({"name": 1.5}, "strings or integers"),
        ({"name": True}, "strings or integers"),
    ],
)
def test_written_history_is_restricted_to_plain_values(
    tmp_path: Path, history: dict[str, object], message: str
) -> None:
    """History entries must use bare keys and string or integer values."""
    ceiling = gate.Ceiling("2.5.1", (_target(),), (history,))
    with pytest.raises(ValueError, match=message):
        gate.write_ceiling(tmp_path / "ceiling.toml", ceiling)


# --- pin, installation and commands ----------------------------------------------------------


def test_pin_failures_are_reported(tmp_path: Path) -> None:
    """A missing pin file and a pin file without mutmut are both refused."""
    with pytest.raises(ValueError, match="cannot read the mutation tool pin"):
        gate.pinned_release(tmp_path)
    (tmp_path / "requirements").mkdir()
    (tmp_path / gate.PIN_FILE).write_text("click==8.5.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not pin mutmut"):
        gate.pinned_release(tmp_path)


def test_installed_release_reads_metadata_and_names_the_lock_when_absent() -> None:
    """An installed distribution reports its version; an absent one names the lock."""
    assert gate.installed_release("pytest") == pytest.__version__
    with pytest.raises(ValueError, match="requirements/ci-mutation.txt"):
        gate.installed_release("no-such-distribution-for-the-gate")


def test_commands_that_cannot_start_or_fail_are_reported(tmp_path: Path) -> None:
    """A missing executable and a failing Git command become gate errors."""
    with pytest.raises(ValueError, match="cannot run"):
        gate._run(tmp_path, ["no-such-command-for-the-mutation-gate"])
    with pytest.raises(ValueError, match="git rev-parse HEAD failed"):
        gate._git(tmp_path, ["rev-parse", "HEAD"])


def test_export_writes_the_committed_tree_into_an_empty_directory(tmp_path: Path) -> None:
    """Export copies committed files only and refuses a non-empty destination."""
    repo = _repository(tmp_path)
    (repo / "src" / "pkg" / "step.py").write_text("uncommitted\n", encoding="utf-8")
    destination = tmp_path / "export"
    destination.mkdir()
    gate.export_head(repo, destination)
    assert (destination / "src" / "pkg" / "step.py").read_text(encoding="utf-8") == MODULE_SOURCE
    with pytest.raises(ValueError, match="must exist and be empty"):
        gate.export_head(repo, destination)


def test_export_keeps_the_committed_bytes_whatever_the_line_ending_setting(tmp_path: Path) -> None:
    """With ``core.autocrlf`` on, the export still holds the committed LF bytes, so digests match everywhere."""
    repo = _repository(tmp_path)
    _git(repo, "config", "core.autocrlf", "true")
    destination = tmp_path / "export"
    destination.mkdir()
    gate.export_head(repo, destination)
    assert (destination / "src" / "pkg" / "step.py").read_bytes() == MODULE_SOURCE.encode()


def test_measure_refuses_a_missing_module_or_runner(tmp_path: Path) -> None:
    """The measurement checks its inputs before it starts the tool."""
    target = gate.Target("step", "src/pkg/step.py", "tools/run_step.sh", "0" * 64, 0, 0, 0)
    with pytest.raises(ValueError, match="module is missing"):
        gate.measure_statuses(tmp_path, target, Path("python"))
    (tmp_path / "src" / "pkg").mkdir(parents=True)
    (tmp_path / "src" / "pkg" / "step.py").write_text(MODULE_SOURCE, encoding="utf-8")
    with pytest.raises(ValueError, match="runner is missing or not executable"):
        gate.measure_statuses(tmp_path, target, Path("python"))


# --- comparison and updates ------------------------------------------------------------------


def _target(**changes: Any) -> gate.Target:
    """Return the recorded fixture target with ``changes`` applied."""
    row = _row(**changes)
    return gate.Target(
        str(row["name"]),
        str(row["module"]),
        str(row["runner"]),
        str(row["source_sha256"]),
        int(str(row["mutants"])),
        int(str(row["survived"])),
        int(str(row["timeout"])),
    )


def _counts(**counts: int) -> dict[str, int]:
    """Return a complete count mapping."""
    return {status: counts.get(status, 0) for status in gate.STATUSES}


def test_compare_accepts_an_equal_measurement_and_names_each_departure() -> None:
    """Equal counts pass; growth, shrinkage, gaps and a changed source are reported."""
    target = _target()
    digest = target.source_sha256
    assert gate.compare(target, _counts(killed=3, survived=1), digest) == []
    assert "--rebaseline" in gate.compare(target, _counts(killed=3, survived=1), "f" * 64)[0]
    grown = gate.compare(target, _counts(killed=2, survived=2), digest)
    assert grown == ["step: survived mutants grew: 1 -> 2"]
    shrunk = gate.compare(target, _counts(killed=4), digest)
    assert shrunk == ["step: ceiling is above the measurement: survived 1 -> 0; lower it with --lower"]
    gaps = gate.compare(target, _counts(killed=2, survived=1, untested=1, skipped=1), digest)
    assert gaps[0] == "step: 2 mutants were not tested"
    assert gaps[1] == "step: 5 mutants were generated, 4 are recorded"


def test_a_target_without_mutants_is_refused() -> None:
    """A module that yields no mutant tests nothing, so it can be neither compared nor recorded."""
    target = _target(mutants=0, survived=0)
    digest = target.source_sha256
    assert gate.compare(target, _counts(), digest) == [
        "step: no mutant was generated in src/pkg/step.py; the target tests nothing"
    ]
    with pytest.raises(ValueError, match="no mutant was generated in src/pkg/step.py"):
        gate.rebaselined(target, _counts(), digest)


def test_lowering_admits_no_debt_and_rebaselining_needs_a_complete_run() -> None:
    """Lowering only follows a complete improvement; rebaselining refuses untested mutants."""
    target = _target()
    digest = target.source_sha256
    assert gate.lowered(target, _counts(killed=4), digest).survived == 0
    with pytest.raises(ValueError, match="cannot lower the ceiling"):
        gate.lowered(target, _counts(killed=2, survived=2), digest)
    renewed = gate.rebaselined(target, _counts(killed=6, survived=2, timeout=1), "e" * 64)
    assert (renewed.source_sha256, renewed.mutants, renewed.survived, renewed.timeout) == ("e" * 64, 9, 2, 1)
    with pytest.raises(ValueError, match="cannot record step"):
        gate.rebaselined(target, _counts(killed=3, untested=1), digest)


# --- the command line with an injected measurement -------------------------------------------


def _main(repo: Path, tmp_path: Path, measure: gate.Measure, *arguments: str) -> int:
    """Run the gate on ``repo`` with a workspace under ``tmp_path``."""
    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)
    return gate.main(["--repo", str(repo), "--workspace", str(workspace), *arguments], measure=measure)


@pytest.mark.usefixtures("pinned")
def test_gate_passes_an_equal_measurement_and_writes_its_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A measurement equal to the record passes and the report lists the mutants."""
    repo = _repository(tmp_path)
    report = tmp_path / "report.json"
    assert _main(repo, tmp_path, _fake(killed=3, survived=1), "--report", str(report)) == 0
    assert "step: 4 mutants: 3 killed, 1 survived" in capsys.readouterr().out
    document = json.loads(report.read_text(encoding="utf-8"))
    assert document["schema"] == gate.REPORT_SCHEMA
    assert document["targets"]["step"]["survived"] == ["4"]


@pytest.mark.usefixtures("pinned")
def test_gate_fails_on_a_new_survivor(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A survivor above the ceiling fails the gate and names the target."""
    repo = _repository(tmp_path)
    assert _main(repo, tmp_path, _fake(killed=2, survived=2)) == 1
    assert "step: survived mutants grew: 1 -> 2" in capsys.readouterr().err


@pytest.mark.usefixtures("pinned")
def test_lower_and_rebaseline_rewrite_the_ceiling(tmp_path: Path) -> None:
    """Lowering keeps the history; rebaselining records the old values as history."""
    repo = _repository(tmp_path)
    policy = repo / gate.DEFAULT_POLICY
    assert _main(repo, tmp_path, _fake(killed=4), "--lower") == 0
    lowered = gate.load_ceiling(policy)
    assert lowered.targets[0].survived == 0
    assert lowered.history == ()
    assert _main(repo, tmp_path, _fake(killed=5, survived=2), "--rebaseline") == 0
    renewed = gate.load_ceiling(policy)
    assert (renewed.targets[0].mutants, renewed.targets[0].survived) == (7, 2)
    assert renewed.history[0]["mutants"] == 4


@pytest.mark.usefixtures("pinned")
def test_unselected_targets_keep_their_record(tmp_path: Path) -> None:
    """Selecting one target rewrites only that target."""
    document = _document(targets=[_row(), _row(name="other")])
    repo = _repository(tmp_path, document)
    assert _main(repo, tmp_path, _fake(killed=4), "--lower", "--target", "step") == 0
    ceiling = gate.load_ceiling(repo / gate.DEFAULT_POLICY)
    assert [target.survived for target in ceiling.targets] == [0, 1]


@pytest.mark.usefixtures("pinned")
def test_unknown_targets_and_release_mismatches_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An unknown target, an unpinned tool and an old ceiling release fail the gate."""
    repo = _repository(tmp_path)
    assert _main(repo, tmp_path, _fake(killed=3, survived=1), "--target", "absent") == 1
    assert "unknown mutation target: absent" in capsys.readouterr().err
    old = _repository(tmp_path / "old", _document(release="2.4.0"))
    assert _main(old, tmp_path, _fake(killed=3, survived=1)) == 1
    assert "record a new measurement with --rebaseline" in capsys.readouterr().err
    monkeypatch.setattr(gate, "installed_release", lambda distribution=gate.DISTRIBUTION: "2.6.0")
    assert _main(repo, tmp_path, _fake(killed=3, survived=1)) == 1
    assert "is not the pinned release 2.5.1" in capsys.readouterr().err


def test_gate_without_the_tool_names_the_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without the pinned tool installed the gate fails and names the lock to install."""
    original = gate.installed_release
    monkeypatch.setattr(
        gate, "installed_release", lambda distribution=gate.DISTRIBUTION: original("no-such-distribution-for-the-gate")
    )
    repo = _repository(tmp_path)
    assert gate.main(["--repo", str(repo)], measure=_fake(killed=3, survived=1)) == 1
    assert "install requirements/ci-mutation.txt" in capsys.readouterr().err


# --- self-check ------------------------------------------------------------------------------


def test_self_check_tree_holds_two_modules_tests_and_runners(tmp_path: Path) -> None:
    """The self-check repository has a strong and a weak target and refuses a used directory."""
    tree = tmp_path / "tree"
    tree.mkdir()
    strong, weak = gate.write_self_check_tree(tree)
    assert (strong.name, weak.name) == ("strong", "weak")
    for target in (strong, weak):
        assert (tree / target.module).read_text(encoding="utf-8") == gate._SELF_CHECK_MODULE
        assert '"$VENV_PY" -m pytest' in (tree / target.runner).read_text(encoding="utf-8")
    assert "assert scale(3, 4) == 12" in (tree / "tests" / "test_strong.py").read_text(encoding="utf-8")
    assert "callable(scale)" in (tree / "tests" / "test_weak.py").read_text(encoding="utf-8")
    assert (tree / "pytest.ini").read_text(encoding="utf-8") == "[pytest]\n"
    with pytest.raises(ValueError, match="must exist and be empty"):
        gate.write_self_check_tree(tree)


def test_self_check_errors_accept_only_the_known_outcome() -> None:
    """The strong module must lose every mutant and the weak module keep every one."""
    good = {"strong": _statuses(killed=2), "weak": _statuses(survived=2)}
    assert gate.self_check_errors(good) == []
    leaky = {"strong": _statuses(killed=1, survived=1), "weak": _statuses(survived=2)}
    assert "strong module must be killed" in gate.self_check_errors(leaky)[0]
    noisy = {"strong": _statuses(killed=2), "weak": _statuses(killed=1, survived=1)}
    assert "weak module must be survived" in gate.self_check_errors(noisy)[0]
    empty = {"strong": _statuses(), "weak": _statuses()}
    assert len(gate.self_check_errors(empty)) == 2


def test_run_self_check_measures_both_targets_in_a_temporary_tree(tmp_path: Path) -> None:
    """Both targets are measured while their tree exists, which is removed afterwards."""
    seen: list[Path] = []

    def measure(tree: Path, target: gate.Target, interpreter: Path, limit: float) -> dict[str, list[str]]:
        """Record the tree and report the known outcome for each self-check target."""
        seen.append(tree)
        assert (tree / target.module).is_file()
        return _statuses(killed=1) if target.name == "strong" else _statuses(survived=1)

    assert gate.run_self_check(tmp_path, Path("python"), 5.0, measure) == []
    assert len(seen) == 2
    assert not seen[0].exists()


@pytest.mark.usefixtures("pinned")
def test_self_check_command_reports_its_outcome(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """``--self-check`` passes on the known outcome and fails otherwise."""
    repo = _repository(tmp_path)

    def right(tree: Path, target: gate.Target, interpreter: Path, limit: float) -> dict[str, list[str]]:
        """Report the known self-check outcome: strong killed, weak survived."""
        return _statuses(killed=1) if target.name == "strong" else _statuses(survived=1)

    assert _main(repo, tmp_path, right, "--self-check") == 0
    assert "Mutation self-check: mutmut 2.5.1; 0 problems" in capsys.readouterr().out
    assert _main(repo, tmp_path, _fake(survived=1), "--self-check") == 1
    assert "strong module must be killed" in capsys.readouterr().err
