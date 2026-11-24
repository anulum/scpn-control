# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Output-destination guards of the MAST disruption commands.
"""MAST disruption commands refuse a destination that would replace one of their inputs.

Each command checks its destinations before it reads an input. A destination
naming an input file, an input directory, the command's own source or the
command's other destination is refused, and every input keeps its bytes. The
inputs here are deliberately not valid evidence: a command that read one before
its destination check would stop with a different error. Run as ``__main__``,
each command reports a refusal or an input failure as one fixed stderr sentence
and exit status 2, without a traceback and without writing a report.
"""

from __future__ import annotations

import importlib
import runpy
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
STAMP = "2026-11-24T00:00:00Z"
ZERO_DIGEST = "0" * 64
INPUT_BYTES = b"input marker, not evidence\n"
ALIAS_REFUSAL = "report output aliases a selected input"


@dataclass(frozen=True)
class Command:
    """One MAST command: its module, input and destination flags, other arguments and refusal sentence."""

    module: str
    files: tuple[str, ...]
    directories: tuple[str, ...]
    destinations: tuple[str, ...]
    extra: tuple[str, ...]
    refusal: str

    @property
    def path(self) -> Path:
        """Return the command's source file."""
        return ROOT / "validation" / f"{self.module}.py"

    def load(self) -> ModuleType:
        """Import the command as a module of the validation package."""
        return importlib.import_module(f"validation.{self.module}")


PINNED_OBJECT = ("--shot-id", "30420", "--expected-manifest-sha256", ZERO_DIGEST)
COMMANDS = (
    Command(
        "audit_mast_disruption_feature_sources",
        (),
        (),
        ("--json-out", "--report-out"),
        (),
        "Could not write the MAST disruption feature-source audit.",
    ),
    Command(
        "audit_mast_label_proxy_sensitivity",
        ("--dataset-report", "--programme-labels"),
        ("--dataset-dir",),
        ("--json-out",),
        ("--generated-at", STAMP),
        "Could not write the MAST label-proxy sensitivity audit.",
    ),
    Command(
        "build_fairmast_disruption_manifest",
        ("--cpf-json",),
        (),
        ("--json-out", "--report-out"),
        ("--dataset-id", "guard-test"),
        "Could not build the FAIR-MAST disruption acquisition campaign.",
    ),
    Command(
        "build_mast_dataset_lineage_manifest",
        ("--spec", "--reconciliation-report", "--transform-spec"),
        ("--campaign-root",),
        ("--json-out",),
        ("--generated-at", STAMP),
        "Could not build the MAST dataset lineage manifest.",
    ),
    Command(
        "design_mast_matched_cohort",
        ("--design-spec", "--proxy-sensitivity"),
        (),
        ("--json-out",),
        ("--generated-at", STAMP),
        "Could not write the MAST matched-cohort design.",
    ),
    Command(
        "evaluate_mast_disruption",
        ("--manifest",),
        ("--shots-dir",),
        ("--json-out", "--report-out"),
        ("--generated-at", STAMP),
        "Could not evaluate the MAST disruption shots.",
    ),
    Command(
        "extract_mast_disruption_channels",
        ("--manifest",),
        ("--artifact-root",),
        ("--json-out",),
        (),
        "Could not write the MAST disruption binding-readiness report.",
    ),
    Command(
        "reconcile_mast_campaign_lineage",
        ("--spec",),
        ("--campaign-root",),
        ("--json-out",),
        ("--generated-at", STAMP),
        "Could not reconcile the MAST campaign lineage.",
    ),
    Command(
        "verify_mast_pilot_replay",
        ("--provenance",),
        ("--object-root",),
        ("--json-out",),
        (
            "--shot-id",
            "30420",
            "--expected-provenance-sha256",
            ZERO_DIGEST,
            "--expected-aggregate-sha256",
            ZERO_DIGEST,
        ),
        "Could not verify the MAST pilot replay.",
    ),
    Command(
        "verify_mast_real_object_alignment",
        ("--manifest",),
        ("--artifact-root",),
        ("--json-out",),
        (*PINNED_OBJECT, "--expected-artifact-sha256", ZERO_DIGEST),
        "Could not verify the MAST real-object alignment.",
    ),
    Command(
        "verify_mast_real_object_smoke",
        ("--manifest",),
        ("--artifact-root",),
        ("--json-out",),
        (*PINNED_OBJECT, "--expected-artifact-sha256", ZERO_DIGEST),
        "Could not verify the MAST real-object smoke.",
    ),
)
BY_MODULE = {command.module: command for command in COMMANDS}
TWO_DESTINATIONS = tuple(command for command in COMMANDS if len(command.destinations) == 2)
INPUT_CASES = [
    pytest.param(command, destination, flag, id=f"{command.module}{destination}={flag}")
    for command in COMMANDS
    for destination in command.destinations
    for flag in (*command.files, *command.directories)
]


def _flag_name(flag: str) -> str:
    """Return a file-name stem for a command-line flag."""
    return flag.removeprefix("--").replace("-", "_")


def _arguments(command: Command, workspace: Path) -> dict[str, Path]:
    """Create the command's inputs under the workspace and choose distinct destinations."""
    paths: dict[str, Path] = {}
    for flag in command.files:
        paths[flag] = workspace / "inputs" / f"{_flag_name(flag)}.json"
        paths[flag].parent.mkdir(parents=True, exist_ok=True)
        paths[flag].write_bytes(INPUT_BYTES)
    for flag in command.directories:
        paths[flag] = workspace / "inputs" / _flag_name(flag)
        paths[flag].mkdir(parents=True)
    for flag in command.destinations:
        paths[flag] = workspace / "outputs" / f"{_flag_name(flag)}.out"
    return paths


def _argv(command: Command, paths: dict[str, Path]) -> list[str]:
    """Return the command's argument vector for the chosen paths."""
    argv = [*command.extra]
    for flag, path in paths.items():
        argv.extend((flag, str(path)))
    return argv


def _input_bytes(paths: dict[str, Path], command: Command) -> dict[str, bytes]:
    """Read the current bytes of every input file."""
    return {flag: paths[flag].read_bytes() for flag in command.files}


def _run_as_main(
    command: Command, argv: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> tuple[int | str | None, str, str]:
    """Run the command file as ``__main__`` and return its exit code, stdout and stderr."""
    command.load()
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "argv", [str(command.path), *argv])
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(str(command.path), run_name="__main__")
    captured = capsys.readouterr()
    return stopped.value.code, captured.out, captured.err


@pytest.mark.parametrize(("command", "destination", "flag"), INPUT_CASES)
def test_a_destination_naming_an_input_is_refused_before_any_read(
    command: Command, destination: str, flag: str, tmp_path: Path
) -> None:
    """A destination equal to an input file or directory is refused and the input keeps its bytes."""
    paths = _arguments(command, tmp_path)
    before = _input_bytes(paths, command)
    paths[destination] = paths[flag]
    with pytest.raises(ValueError, match=ALIAS_REFUSAL):
        command.load().main(_argv(command, paths))
    assert _input_bytes(paths, command) == before
    assert all(paths[name].is_dir() for name in command.directories)
    assert not (tmp_path / "outputs").exists()


@pytest.mark.parametrize("command", COMMANDS, ids=lambda command: command.module)
def test_a_destination_naming_the_command_source_is_refused(
    command: Command, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each destination is checked against the command's own source file, which keeps its bytes."""
    module = command.load()
    source = tmp_path / "source" / command.path.name
    source.parent.mkdir()
    shutil.copyfile(command.path, source)
    monkeypatch.setattr(module, "__file__", str(source))
    for destination in command.destinations:
        paths = _arguments(command, tmp_path / destination.removeprefix("--"))
        paths[destination] = source
        with pytest.raises(ValueError, match=ALIAS_REFUSAL):
            module.main(_argv(command, paths))
    assert source.read_bytes() == command.path.read_bytes()


@pytest.mark.parametrize("command", TWO_DESTINATIONS, ids=lambda command: command.module)
def test_the_json_and_markdown_destinations_must_differ(command: Command, tmp_path: Path) -> None:
    """A command with two reports refuses one path for both, so neither report replaces the other."""
    paths = _arguments(command, tmp_path)
    paths["--report-out"] = paths["--json-out"]
    with pytest.raises(ValueError, match=ALIAS_REFUSAL):
        command.load().main(_argv(command, paths))
    assert not (tmp_path / "outputs").exists()


@pytest.mark.parametrize("destination", BY_MODULE["evaluate_mast_disruption"].destinations)
def test_the_evaluation_protects_every_shot_it_loads(destination: str, tmp_path: Path) -> None:
    """The evaluation checks its destinations against each ``.npz`` file of the shots directory."""
    command = BY_MODULE["evaluate_mast_disruption"]
    paths = _arguments(command, tmp_path)
    shot = paths["--shots-dir"] / "shot_30420.npz"
    shot.write_bytes(INPUT_BYTES)
    paths[destination] = shot
    with pytest.raises(ValueError, match=ALIAS_REFUSAL):
        command.load().main(_argv(command, paths))
    assert shot.read_bytes() == INPUT_BYTES


@pytest.mark.parametrize("command", COMMANDS, ids=lambda command: command.module)
def test_run_as_main_a_refusal_exits_2_with_one_fixed_sentence(
    command: Command, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Run as ``__main__``, an aliased destination exits 2 with the command's sentence and no traceback."""
    paths = _arguments(command, tmp_path)
    if command.files:
        before = _input_bytes(paths, command)
        paths[command.destinations[0]] = paths[command.files[0]]
    else:
        before = {}
        paths[command.destinations[-1]] = paths[command.destinations[0]]
    code, out, err = _run_as_main(command, _argv(command, paths), monkeypatch, capsys)
    assert (code, out, err) == (2, "", f"{command.refusal}\n")
    assert _input_bytes(paths, command) == before
    assert not (tmp_path / "outputs").exists()


@pytest.mark.parametrize("command", COMMANDS, ids=lambda command: command.module)
def test_run_as_main_an_input_failure_exits_2_without_a_report(
    command: Command, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Run as ``__main__`` with distinct destinations, invalid inputs exit 2 and no report is written.

    The feature-source audit reads no input, so its failure is a JSON
    destination whose parent directory is an ordinary file.
    """
    paths = _arguments(command, tmp_path)
    if not command.files:
        blocker = tmp_path / "outputs"
        blocker.write_bytes(INPUT_BYTES)
        paths["--json-out"] = blocker / "audit.json"
    code, out, err = _run_as_main(command, _argv(command, paths), monkeypatch, capsys)
    assert (code, out, err) == (2, "", f"{command.refusal}\n")
    for destination in command.destinations:
        assert not paths[destination].exists()
