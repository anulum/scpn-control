# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Tests for the release SBOM guard.

"""The SBOM of a release describes the package and its locked dependencies."""

from __future__ import annotations

import copy
import json
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml
from hypothesis import given
from hypothesis import strategies as st
from packaging.requirements import Requirement

from tools.check_release_sbom import (
    canonical_name,
    locked_versions,
    main,
    sbom_problems,
)

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "requirements/ci-wheel-smoke.txt"
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def _document(pins: dict[str, str], name: str = PROJECT["name"], version: str = PROJECT["version"]) -> dict[str, Any]:
    """Return a CycloneDX document with one component for each pin."""
    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.6",
        "metadata": {"component": {"name": name, "version": version}},
        "components": [{"type": "library", "name": package, "version": pin} for package, pin in pins.items()],
    }


def _run(tmp_path: Path, document: object, *more: str) -> int:
    """Write the document and run the command on it."""
    path = tmp_path / "sbom.json"
    path.write_bytes(json.dumps(document).encode())
    return main([str(path), str(LOCK), *more])


def test_the_runtime_lock_holds_every_declared_dependency() -> None:
    """The lock that the SBOM is compared with covers the package's own list."""
    locked = locked_versions(LOCK.read_text(encoding="utf-8"))
    declared = {canonical_name(Requirement(line).name) for line in PROJECT["dependencies"]}
    assert declared and declared <= set(locked)


def test_a_document_of_the_locked_packages_passes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Names are compared in their normalised form."""
    locked = locked_versions(LOCK.read_text(encoding="utf-8"))
    spelled = {name.replace("-", "_").upper(): pin for name, pin in locked.items()}
    assert _run(tmp_path, _document(spelled)) == 0
    assert f"its {len(locked)} locked packages" in capsys.readouterr().out


def test_the_document_of_release_0_25_0_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Up to 0.25.0 the SBOM listed the tools of the release job and named no root."""
    released = _document({"cyclonedx-bom": "7.5.0", "build": "1.6.1", "jsonschema": "4.26.0"})
    released["metadata"] = {}
    released["components"] += [{"type": "library", "name": "build", "version": "1.6.1"}]
    assert _run(tmp_path, released) == 1
    printed = capsys.readouterr().out
    assert f"the root component is not {PROJECT['name']} {PROJECT['version']}" in (printed)
    assert "cyclonedx-bom is not in the runtime lock" in printed
    assert "build is listed 2 times" in printed
    locked = locked_versions(LOCK.read_text(encoding="utf-8"))
    assert f"numpy {locked['numpy']} is missing" in printed


@pytest.mark.parametrize(("name", "version"), [("other", PROJECT["version"]), (PROJECT["name"], "0.0.1")])
def test_another_root_component_is_refused(name: str, version: str) -> None:
    """Both the name and the version of the root have to match."""
    pins = {"numpy": "2.5.4"}
    assert sbom_problems(_document(pins, name, version), pins, PROJECT["name"], PROJECT["version"]) == [
        f"the root component is not {PROJECT['name']} {PROJECT['version']}"
    ]


@pytest.mark.parametrize("document", [[], {}, {"bomFormat": "SPDX"}, None, 7])
def test_another_document_is_refused(tmp_path: Path, document: object) -> None:
    """Only a CycloneDX object is read further."""
    assert _run(tmp_path, document) == 1


@pytest.mark.parametrize("components", [None, {}, ["numpy"], 3])
def test_a_document_without_component_objects_is_refused(components: object) -> None:
    """The component list has to be a list of objects."""
    pins = {"numpy": "2.5.4"}
    document = _document(pins) | {"components": components}
    assert sbom_problems(document, pins, PROJECT["name"], PROJECT["version"]) == [
        "the document has no list of components"
    ]


@pytest.mark.parametrize("metadata", [None, [], {"component": "numpy"}])
def test_malformed_metadata_counts_as_a_wrong_root(metadata: object) -> None:
    """A damaged root never ends in a traceback."""
    pins = {"numpy": "2.5.4"}
    document = _document(pins) | {"metadata": metadata}
    (problem,) = sbom_problems(document, pins, PROJECT["name"], PROJECT["version"])
    assert problem.startswith("the root component is not")


@pytest.mark.parametrize("data", [b"{", b"\xff\xfe", b""])
def test_unreadable_input_fails_without_its_content(
    tmp_path: Path, data: bytes, capsys: pytest.CaptureFixture[str]
) -> None:
    """The message names the kind of error only."""
    path = tmp_path / "sbom.json"
    path.write_bytes(data)
    assert main([str(path), str(LOCK)]) == 1
    printed = capsys.readouterr().out
    assert printed.startswith("FAIL: an input cannot be read (")
    assert str(tmp_path) not in printed


def test_a_missing_file_or_project_table_fails(tmp_path: Path) -> None:
    """Every input is needed."""
    assert main([str(tmp_path / "absent.json"), str(LOCK)]) == 1
    project = tmp_path / "pyproject.toml"
    project.write_bytes(b"[tool]\n")
    assert _run(tmp_path, _document({}), "--pyproject", str(project)) == 1


def test_an_empty_lock_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """An SBOM without components must not pass against a lock without pins."""
    sbom, lock = tmp_path / "sbom.json", tmp_path / "lock.txt"
    sbom.write_bytes(json.dumps(_document({})).encode())
    lock.write_bytes(b"# nothing\n")
    assert main([str(sbom), str(lock)]) == 1
    assert "lock.txt pins no package" in capsys.readouterr().out


_NAMES = st.from_regex(r"[a-z][a-z0-9]{0,6}(-[a-z0-9]{1,4})?", fullmatch=True)
_VERSIONS = st.from_regex(r"[0-9]{1,3}(\.[0-9]{1,3}){0,2}", fullmatch=True)


@given(st.dictionaries(_NAMES, _VERSIONS, min_size=1, max_size=6), st.data())
def test_any_single_change_of_a_component_is_found(pins: dict[str, str], data: st.DataObject) -> None:
    """The exact list passes; a missing, extra, doubled or moved one does not."""
    lock = "".join(f"{name}=={pin} \\\n    --hash=x\n" for name, pin in pins.items())
    locked = locked_versions(lock)
    assert locked == pins
    good = _document(pins)
    assert sbom_problems(good, locked, PROJECT["name"], PROJECT["version"]) == []

    index = data.draw(st.integers(0, len(pins) - 1))
    changed = [copy.deepcopy(good) for _ in range(4)]
    del changed[0]["components"][index]
    changed[1]["components"].append({"name": "zz-not-locked", "version": "1"})
    changed[2]["components"].append(changed[2]["components"][index])
    changed[3]["components"][index]["version"] += ".1"
    for document in changed:
        problems = sbom_problems(document, locked, PROJECT["name"], PROJECT["version"])
        assert len(problems) == 1, problems


def test_only_the_pins_of_this_interpreter_count() -> None:
    """A lock for several Python versions names a package once for each of them."""
    here = f'python_full_version >= "{sys.version_info.major}.{sys.version_info.minor}"'
    lock = f"numpy==2.5.5 ; {here} \\\n    --hash=x\nnumpy==2.4.6 ; python_version < '3' \\\n    --hash=x\n"
    assert locked_versions(lock) == {"numpy": "2.5.5"}


@pytest.mark.parametrize(
    ("workflow", "job"), [("release.yml", "release"), ("ci-build-package.yml", "release-env-smoke")]
)
def test_the_release_and_its_rehearsal_describe_the_runtime_lock(workflow: str, job: str) -> None:
    """Both make the SBOM from an environment of the lock and check the result."""
    text = (ROOT / ".github/workflows" / workflow).read_text(encoding="utf-8")
    steps = yaml.safe_load(text)["jobs"][job]["steps"]
    (command,) = [step["run"] for step in steps if step.get("name") == "Generate and check the SBOM"]
    environment = '"$RUNNER_TEMP/runtime/bin/python"'
    commands = (
        'python -m venv --without-pip "$RUNNER_TEMP/runtime"',
        f"python -m pip --python {environment} install --require-hashes --no-deps -r requirements/ci-wheel-smoke.txt",
        f"cyclonedx-py environment {environment} --pyproject pyproject.toml --mc-type library"
        " --output-reproducible --output-format JSON --output-file sbom.json",
        "python tools/check_release_sbom.py sbom.json requirements/ci-wheel-smoke.txt",
    )
    joined = " ".join(command.replace("\\\n", " ").split())
    positions = [joined.index(part) for part in commands]
    assert positions == sorted(positions)
    assert joined.endswith(commands[-1])


def test_the_release_attests_the_checked_document() -> None:
    """The document is made before the checksums and the attestation read it."""
    text = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
    made = text.index("Generate and check the SBOM")
    assert made < text.index("sha256sum dist/*.tar.gz sbom.json") < text.index("attest-build-provenance@")
