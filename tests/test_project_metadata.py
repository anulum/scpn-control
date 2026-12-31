# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Project Metadata Tests
"""Regression tests for repository metadata and packaging configuration."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pytest
import yaml
from packaging.requirements import Requirement
from packaging.version import Version

from scpn_control.control.quantum_disruption_bridge import QUANTUM_BACKEND_OWNER
from tools import check_version_sync
from tools.ci_workflow_inventory import read_ci_workflow_source

ROOT = Path(__file__).resolve().parents[1]


def _load_pyproject() -> dict[str, Any]:
    """Return the parsed project metadata from the repository pyproject."""
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_python_and_spo_dependency_contract_is_bounded_and_locked() -> None:
    """Bind supported Python versions to the immutable public SPO release."""
    project = cast("dict[str, Any]", _load_pyproject()["project"])
    classifiers = cast("list[str]", project["classifiers"])
    dependencies = [Requirement(item) for item in cast("list[str]", project["dependencies"])]
    spo = next(item for item in dependencies if item.name == "scpn-phase-orchestrator")

    assert project["requires-python"] == ">=3.11.5,<3.15"
    assert "Programming Language :: Python :: 3.10" not in classifiers
    assert {
        item.rsplit(" :: ", 1)[-1] for item in classifiers if item.startswith("Programming Language :: Python :: 3.")
    } == {
        "3.11",
        "3.12",
        "3.13",
        "3.14",
    }
    assert spo.url is None
    # The range starts at the release that the lock installs and that the device review
    # admission binds. A later 2.x may stand beside it; that one gate then refuses.
    assert Version("2.0.0") in spo.specifier
    assert Version("2.9.0") in spo.specifier
    assert Version("1.7.1") not in spo.specifier
    assert Version("3.0.0") not in spo.specifier

    lock_input = (ROOT / "requirements/ci-deps.in").read_text(encoding="utf-8")
    lock = (ROOT / "requirements/ci-deps.txt").read_text(encoding="utf-8")
    workflow = read_ci_workflow_source()
    assert "scpn-phase-orchestrator==2.0.0" in lock_input
    assert "scpn-phase-orchestrator==2.0.0" in lock
    assert "d181091f24741ec49f9cf3f3e8e8e9bde26f7c2be25a9b820425fbc9a6969bff" in lock
    assert "2d59ea6506edda59dd6ce80dc981aa1cca97bbe160ffaf44a9a60673ac89939f" in lock
    # Each supported version runs in its own Ubuntu test lane (sharded in CI).
    assert "lane: [linux-3.11, linux-3.12, linux-3.13, linux-3.14, windows-3.12, macos-3.12]" in workflow
    for version in ("3.11", "3.12", "3.13", "3.14"):
        assert f'{{lane: linux-{version}, os: ubuntu-24.04, python-version: "{version}"}}' in workflow


def test_every_crate_states_the_oldest_compiler_that_ci_checks() -> None:
    """Each manifest carries the one oldest release, and the Rust job checks with it."""
    crates = ROOT / "scpn-control-rs"
    workspace = tomllib.loads((crates / "Cargo.toml").read_text(encoding="utf-8"))["workspace"]
    oldest = workspace["package"]["rust-version"]
    for member in workspace["members"]:
        package = tomllib.loads((crates / member / "Cargo.toml").read_text(encoding="utf-8"))["package"]
        assert package["rust-version"] == {"workspace": True}, member
    fuzz = tomllib.loads((crates / "fuzz/Cargo.toml").read_text(encoding="utf-8"))["package"]
    assert fuzz["rust-version"] == oldest
    assert f"cargo +{oldest} check --workspace --all-targets --locked" in read_ci_workflow_source()


def _write_release_metadata(root: Path, version: str) -> None:
    """Create a minimal metadata tree that satisfies the version-sync guard."""
    (root / "docs").mkdir()
    (root / "pyproject.toml").write_text(f'[project]\nversion = "{version}"\n', encoding="utf-8")
    (root / "CITATION.cff").write_text(f'version: "{version}"\n', encoding="utf-8")
    (root / ".zenodo.json").write_text(f'{{"version": "{version}"}}\n', encoding="utf-8")
    (root / "docs" / "api.md").write_text(version, encoding="utf-8")
    (root / "README.md").write_text(
        "\n".join(
            [
                "https://img.shields.io/pypi/v/scpn-control",
                "https://img.shields.io/pypi/pyversions/scpn-control",
                "https://pepy.tech/project/scpn-control",
                "https://static.pepy.tech/badge/scpn-control",
                f"| Package version | {version} |",
                f"git tag v{version}",
            ]
        ),
        encoding="utf-8",
    )
    (root / "docs" / f"release_notes_v{version}.md").write_text(
        "\n".join(
            [
                f"# SCPN Control v{version} Release Notes",
                "## Publication boundary",
                "This source-level release history treats hosted status as external mutable state.",
            ]
        ),
        encoding="utf-8",
    )


def test_facility_optional_extra_declares_mdsplus_thin_client() -> None:
    """Require the facility extra to expose the MDSplus thin client."""
    pyproject = _load_pyproject()

    project = cast("dict[str, Any]", pyproject["project"])
    extras = cast("dict[str, list[str]]", project["optional-dependencies"])
    assert "facility" in extras
    assert "mdsthin>=1.6.3" in extras["facility"]
    assert "mdsthin>=1.6.3" in extras["all"]


def test_fusion_optional_extra_pins_the_ida_solver_major() -> None:
    """Keep the CONTROL IDA facade on FUSION 4.1 or a later 4.x release, with its JAX."""
    pyproject = _load_pyproject()

    project = cast("dict[str, Any]", pyproject["project"])
    extras = cast("dict[str, list[str]]", project["optional-dependencies"])
    requirement = "scpn-fusion[ml]>=4.1,<5.0"
    assert extras["fusion"] == [requirement]
    assert requirement in extras["all"]
    assert not any(r.startswith("scpn-fusion>") for r in extras["all"])


def test_mypy_optional_overrides_do_not_hide_removed_first_party_modules() -> None:
    """Keep optional mypy imports aligned with live repository modules."""
    pyproject = _load_pyproject()
    tool_config = cast("dict[str, Any]", pyproject["tool"])
    mypy_config = cast("dict[str, Any]", tool_config["mypy"])
    overrides = cast("list[dict[str, object]]", mypy_config["overrides"])

    override_modules: set[str] = set()
    for override in overrides:
        configured_modules = override.get("module")
        if isinstance(configured_modules, str):
            override_modules.add(configured_modules)
        elif isinstance(configured_modules, list):
            override_modules.update(module for module in configured_modules if isinstance(module, str))
        else:
            msg = "mypy override entries must declare module as a string or string list"
            raise AssertionError(msg)

    assert "director_module" not in override_modules


def test_version_sync_guard_covers_release_badges_and_metadata() -> None:
    """Run the release metadata guard through its production CLI path."""
    assert check_version_sync.main() == 0

    result = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "check_version_sync.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    version = _load_pyproject()["project"]["version"]
    assert f"OK: all versions and release metadata = {version}" in result.stdout


def test_version_sync_guard_fails_without_canonical_version(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Missing canonical metadata must fail closed."""
    monkeypatch.setattr(check_version_sync, "ROOT", tmp_path)

    assert check_version_sync.main() == 1
    assert "could not extract version from pyproject.toml" in capsys.readouterr().out


def test_version_sync_guard_reports_metadata_drift(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Version, docs, README badge, and release-note drift must fail together."""
    _write_release_metadata(tmp_path, "1.2.3")
    (tmp_path / "CITATION.cff").write_text('version: "1.2.2"\n', encoding="utf-8")
    (tmp_path / ".zenodo.json").write_text('{"version": "1.2.1"}\n', encoding="utf-8")
    (tmp_path / "docs" / "api.md").write_text("old-version", encoding="utf-8")
    (tmp_path / "README.md").write_text("https://img.shields.io/pypi/v/scpn-control\n", encoding="utf-8")
    (tmp_path / "docs" / "release_notes_v1.2.3.md").unlink()
    monkeypatch.setattr(check_version_sync, "ROOT", tmp_path)

    assert check_version_sync.main() == 1
    output = capsys.readouterr().out
    assert "CITATION.cff has '1.2.2'" in output
    assert ".zenodo.json has '1.2.1'" in output
    assert "docs/api.md version marker missing '1.2.3'" in output
    assert "README Python-version badge" in output
    assert "release-note heading file docs/release_notes_v1.2.3.md does not exist" in output
    assert "check(s) out of sync" in output


def test_version_sync_guard_refuses_missing_secondary_metadata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Missing required secondary versions and badges fail the release-text guard."""
    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "1.2.3"\n', encoding="utf-8")
    monkeypatch.setattr(check_version_sync, "ROOT", tmp_path)

    assert check_version_sync.main() == 1
    output = capsys.readouterr().out
    assert "MISSING: could not extract version from CITATION.cff" in output
    assert "MISSING: could not extract version from .zenodo.json" in output
    assert "README PyPI version badge file README.md does not exist" in output


# Zenodo relation-type vocabulary, read from
# https://zenodo.org/api/vocabularies/relationtypes on 2026-09-29 (34 entries).
# Zenodo does not accept the DataCite relations ``isRelatedTo`` and
# ``isAlternateIdentifier``; a release whose metadata names one is not archived.
ZENODO_RELATION_TYPES = frozenset(
    {
        "cites",
        "compiles",
        "continues",
        "describes",
        "documents",
        "hasmetadata",
        "haspart",
        "hasversion",
        "iscitedby",
        "iscompiledby",
        "iscontinuedby",
        "isderivedfrom",
        "isdescribedby",
        "isdocumentedby",
        "isidenticalto",
        "ismetadatafor",
        "isnewversionof",
        "isobsoletedby",
        "isoriginalformof",
        "ispartof",
        "ispreviousversionof",
        "ispublishedin",
        "isreferencedby",
        "isrequiredby",
        "isreviewedby",
        "issourceof",
        "issupplementedby",
        "issupplementto",
        "isvariantformof",
        "isversionof",
        "obsoletes",
        "references",
        "requires",
        "reviews",
    }
)
ZENODO_CONCEPT_DOI = "10.5281/zenodo.18804939"


def _zenodo_relations() -> dict[str, str]:
    """Return the ``.zenodo.json`` related identifiers as ``identifier -> relation``."""
    metadata = json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))
    related = cast("list[dict[str, str]]", metadata["related_identifiers"])
    return {item["identifier"]: item["relation"] for item in related}


def test_zenodo_relations_are_in_the_zenodo_relation_vocabulary() -> None:
    """Every archive relation must be one Zenodo accepts, compared case-insensitively."""
    relations = _zenodo_relations()

    assert len(relations) >= 1
    rejected = sorted(r for r in relations.values() if r.lower() not in ZENODO_RELATION_TYPES)
    assert rejected == []
    assert len(ZENODO_RELATION_TYPES) == 34


def test_zenodo_relations_match_the_package_dependency_contract() -> None:
    """Sibling-project relations must describe links the package actually has."""
    relations = _zenodo_relations()
    pyproject = _load_pyproject()
    project = cast("dict[str, Any]", pyproject["project"])
    extras = cast("dict[str, list[str]]", project["optional-dependencies"])

    assert relations["https://pypi.org/project/scpn-control/"] == "isVariantFormOf"
    assert relations["https://github.com/anulum/scpn-fusion-core"] == "references"
    assert "scpn-fusion[ml]>=4.1,<5.0" in extras["fusion"]
    assert relations["https://github.com/anulum/scpn-quantum-control"] == "references"
    assert QUANTUM_BACKEND_OWNER == "scpn-quantum-control"


def test_citation_doi_is_the_zenodo_concept_doi_shown_in_the_readme() -> None:
    """Cite the concept DOI, which resolves to the latest archived version."""
    citation = cast("dict[str, Any]", yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8")))
    identifiers = cast("list[dict[str, str]]", citation["identifiers"])
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    assert citation["doi"] == ZENODO_CONCEPT_DOI
    concept = [item for item in identifiers if item["description"] == "Zenodo concept DOI (all versions)"]
    assert [item["value"] for item in concept] == [ZENODO_CONCEPT_DOI]
    assert f"https://doi.org/{ZENODO_CONCEPT_DOI}" in readme
    labels = {item["value"]: item["description"] for item in identifiers}
    assert labels["10.5281/zenodo.18821816"] == "Zenodo archive (v0.4.0)"
    assert labels["10.5281/zenodo.23045316"] == "Zenodo archive (v0.23.0)"
    assert labels["10.5281/zenodo.24500963"] == "Zenodo archive (v0.24.0)"
    assert labels["10.5281/zenodo.24856117"] == "Zenodo archive (v0.25.0)"


def test_zenodo_text_and_date_describe_the_recorded_version() -> None:
    """Archive text names only the recorded version and its changelog release date."""
    metadata = json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))
    version = cast("str", metadata["version"])
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    heading = re.search(rf"^## \[{re.escape(version)}\] - (\d{{4}}-\d{{2}}-\d{{2}})$", changelog, re.MULTILINE)

    assert heading is not None
    assert metadata["publication_date"] == heading.group(1)
    assert f"v{version}" in metadata["notes"]
    for field in ("description", "notes"):
        assert set(re.findall(r"\bv(\d+\.\d+\.\d+)\b", metadata[field])) <= {version}


# Each blocked claim in the archive text, with the file and sentence that still gate it.
# While the sentence is present, the archive text must keep the claim blocked.
_ZENODO_BLOCKED_CLAIM_GATES = (
    (
        "Predictive EFIT/P-EFIT",
        "README.md",
        "evidence therefore remains fail closed for predictive EFIT/P-EFIT claims",
    ),
    (
        "nonlinear Cyclone Base Case saturation",
        "docs/validation.md",
        "kept the saturated `chi_i` claim blocked",
    ),
    (
        "external-code gyrokinetic agreement",
        "README.md",
        "Full quantitative GK claims still require external-code validation on identical inputs",
    ),
    (
        "target-hardware real-time operation",
        "README.md",
        "unqualified local runs do not support hardware-in-the-loop real-time claims",
    ),
    ("plant deployment", "README.md", "not a certified ITER plant deployment"),
)


def test_zenodo_blocked_claims_cover_every_claim_the_documentation_still_gates() -> None:
    """The archive text must not state narrower limits than the repository evidences."""
    description = json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))["description"]
    sentence = next(s for s in description.split(". ") if "remain blocked until matching evidence exists" in s)
    gated = 0
    for claim, source, gate in _ZENODO_BLOCKED_CLAIM_GATES:
        document = " ".join((ROOT / source).read_text(encoding="utf-8").split())
        if gate in document:
            gated += 1
            assert claim in sentence, f"{source} still gates {claim!r}"

    assert gated >= 1


# Canonical GNU AGPL-3.0 text, https://www.gnu.org/licenses/agpl-3.0.txt, read on 2026-09-29.
FSF_AGPL_SHA256 = "0d96a4ff68ad6d4b6f1f30f713b18d5184912ba8dd389f86aa7710db079abcb0"
_FSF_NOTICE_PLACEHOLDER = (
    "    <one line to give the program's name and a brief idea of what it does.>\n"
    "    Copyright (C) <year>  <name of author>\n"
)
_NOTICE_START = 'the "copyright" line and a pointer to where the full notice is found.\n\n'
_NOTICE_END = "\n\n    This program is free software: you can redistribute it and/or modify\n"
_SPDX_TAG = "SPDX-License-" + "Identifier:"
LICENCE = "AGPL-3.0-or-later"


def _end_year(text: str, concepts: str, code: str) -> int:
    """Return the end year that both ownership lines in ``text`` share.

    A file carries the year of its last change. So every year from 2026 to the
    current one is right, and a year that has not begun is not.
    """
    years = [re.findall(re.escape(line).replace("YEAR", r"(\d{4})"), text) for line in (concepts, code)]
    assert len(years[0]) == 1 and years[0] == years[1], years
    year = int(years[0][0])
    assert 2026 <= year <= datetime.now(UTC).year
    return year


def _split_license_notice() -> tuple[str, list[str]]:
    """Return the LICENSE text with the FSF placeholder restored, and the project notice lines."""
    text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    start = text.index(_NOTICE_START) + len(_NOTICE_START)
    end = text.index(_NOTICE_END, start)
    return text[:start] + _FSF_NOTICE_PLACEHOLDER + text[end + 1 :], text[start:end].splitlines()


def test_root_license_is_the_standard_agpl_text_with_this_project_notice() -> None:
    """Scanners must match the standard text; only the notice names this project."""
    standard, notice = _split_license_notice()

    assert hashlib.sha256(standard.encode("utf-8")).hexdigest() == FSF_AGPL_SHA256
    assert notice[0].startswith("    SCPN Control — ")
    assert _end_year(
        "\n".join(notice),
        "    © Concepts 1996–YEAR Miroslav Šotek. All rights reserved.",
        "    © Code 2020–YEAR Miroslav Šotek. All rights reserved.",
    )
    assert f"    {_SPDX_TAG} {LICENCE}" in notice
    for other_project in ("Fusion", "Quantum", "Phase Orchestrator", "Studio"):
        assert all(other_project not in line for line in notice)


def test_licence_is_declared_identically_on_every_metadata_surface() -> None:
    """LICENSE, LICENSES/, NOTICE and every package manifest state the same licence."""
    project = cast("dict[str, Any]", _load_pyproject()["project"])
    citation = cast("dict[str, Any]", yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8")))
    zenodo = json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))
    studio_web = json.loads((ROOT / "studio-web" / "package.json").read_text(encoding="utf-8"))
    notice = (ROOT / "NOTICE.md").read_text(encoding="utf-8")
    crates = ROOT / "scpn-control-rs"
    cargo_manifests = sorted([crates / "fuzz" / "Cargo.toml", *(crates / "crates").glob("*/Cargo.toml")])

    assert (ROOT / "LICENSES" / f"{LICENCE}.txt").is_file()
    assert [project["license"], citation["license"], zenodo["license"], studio_web["license"]] == [LICENCE] * 4
    assert len(cargo_manifests) >= 3
    for manifest in cargo_manifests:
        cargo = tomllib.loads(manifest.read_text(encoding="utf-8"))
        assert cargo["package"]["license"] == LICENCE, manifest
    assert _end_year(notice, "© Concepts 1996–YEAR Miroslav Šotek.", "© Code 2020–YEAR Miroslav Šotek.")


def test_tracked_files_use_valid_spdx_lines_and_the_canonical_start_year() -> None:
    """No tracked file may carry ``X | text`` SPDX expressions or the retired 1998 start year."""
    listed = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True).stdout
    piped_spdx = re.compile(re.escape(_SPDX_TAG) + r"[^\n|]*\|")
    retired_year = re.compile("\u00a9 1998")
    offenders: list[str] = []
    for name in listed.decode("utf-8").split("\0"):
        path = ROOT / name
        if not name or not path.is_file():
            continue
        data = path.read_bytes()
        if b"\0" in data:
            continue
        text = data.decode("utf-8", errors="replace")
        if piped_spdx.search(text) or retired_year.search(text):
            offenders.append(name)

    assert offenders == []


def test_reuse_blanket_copyright_states_both_canonical_header_years() -> None:
    """Files without their own header receive the concepts and code years every header states."""
    reuse_path = ROOT / "REUSE.toml"
    text = reuse_path.read_text(encoding="utf-8")
    concepts = re.search("© Concepts (\\d{4})–(\\d{4}) Miroslav Šotek", text)
    code = re.search("© Code (\\d{4})–(\\d{4}) Miroslav Šotek", text)
    assert concepts is not None
    assert code is not None
    blanket = tomllib.loads(text)["annotations"][0]

    assert blanket["path"] == "**"
    assert blanket["SPDX-License-Identifier"] == "AGPL-3.0-or-later"
    assert blanket["SPDX-FileCopyrightText"] == [
        f"{concepts[1]}-{concepts[2]} Miroslav Šotek <protoscience@anulum.li> (concepts)",
        f"{code[1]}-{code[2]} Miroslav Šotek <protoscience@anulum.li> (code)",
    ]


def test_every_declaration_of_a_package_gives_the_same_range() -> None:
    """A floor raised for a published fault is raised in each extra and requirement file that repeats it."""
    project = _load_pyproject()["project"]
    declared: dict[str, set[str]] = {}
    for text in [
        *project["dependencies"],
        *(item for extra in project["optional-dependencies"].values() for item in extra),
    ]:
        requirement = Requirement(text)
        declared.setdefault(requirement.name, set()).add(str(requirement.specifier))
    assert {name: ranges for name, ranges in declared.items() if len(ranges) > 1} == {}

    repeated = 0
    for name in (
        "requirements.txt",
        *(f"requirements/ci-{lane}.in" for lane in ("deps", "docs", "mast", "wheel-smoke")),
    ):
        for line in (ROOT / name).read_text(encoding="utf-8").splitlines():
            if not line or line.startswith(("#", "-")):
                continue
            requirement = Requirement(line.split(" #")[0])
            if requirement.name in declared and "==" not in str(requirement.specifier):
                assert {str(requirement.specifier)} == declared[requirement.name], (name, requirement.name)
                repeated += 1
    assert repeated


def test_mast_optional_runtime_is_locked_and_installed_in_full_test_lane() -> None:
    """Real Zarr conversion has declared dependencies and a hash-pinned matrix installer."""
    project = _load_pyproject()["project"]
    extras = project["optional-dependencies"]
    declared = {req.name: req for text in extras["mast-data"] for req in [Requirement(text)]}
    assert set(declared) == {"xarray", "zarr"}
    assert Version("3.5.0") in declared["zarr"].specifier
    assert Version("3.4.2") not in declared["zarr"].specifier, "Zarr before 3.5 has published faults"
    for extra in ("all", "dev", "mast-acquisition"):
        assert set(extras["mast-data"]) <= set(extras[extra])
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    project_lock = next(item for item in lock["package"] if item["name"] == project["name"])
    for extra in ("mast-data", "mast-acquisition"):
        runtime = {req.name: req for text in extras[extra] for req in [Requirement(text)]}
        dependencies = project_lock["optional-dependencies"][extra]
        assert {item["name"] for item in dependencies} == set(runtime)
        for name, req in runtime.items():
            versions: list[Version] = []
            for dependency in dependencies:
                if dependency["name"] != name:
                    continue
                records = [
                    item
                    for item in lock["package"]
                    if item["name"] == name
                    and ("version" not in dependency or item["version"] == dependency["version"])
                    and ("source" not in dependency or item["source"] == dependency["source"])
                ]
                assert records
                versions.extend(Version(item["version"]) for item in records)
            assert versions and all(version in req.specifier for version in versions)
    pinned = (ROOT / "requirements/ci-mast.txt").read_text(encoding="utf-8")
    for name, req in declared.items():
        version = re.search(rf"^{name}==([^\s]+)", pinned, re.MULTILINE)
        assert version is not None
        assert Version(version[1]) in req.specifier
    assert "--hash=sha256:" in pinned
    assert "pip install --require-hashes -r requirements/ci-mast.txt" in read_ci_workflow_source()


_BRAND_KIT_SHA256 = {
    "PROTOSCIENCE.svg": "4e9ce3e8daad06abfd40adaacf6cc1eb0fb9d5de54ce870f6811716f6cba4763",
    "PROTOSCIENCE_transparent.png": "b92ca43e3d9efb4450404700bab83d98d32dcaf1bd29cafead7c609f9ef5df2f",
    "anulum_aaa.svg": "350b0de8ade43bc49fcc36a3970f9fc6bbcc0e4f263f379d660f88e31cb30115",
    "anulum_aaa_transparent.png": "ff8aed2b25fc66a5f8092df7d7580a9e298c82d0f65716b81c852a1eed3a4e5e",
    "SCPN-SYSTEMS-INTEGRATION/SCPN-SIC_emblem_color.svg": "0c2319a3bb8f3f4ab92892754d88776a9d710b255ee85f6c2c92db30d0d35fc4",
    "SCPN-SYSTEMS-INTEGRATION/SCPN-SIC_emblem_color_2048.png": "924621d3effa5f2c8e78d9701c6d7827bb2474fc1068df50a17527a676cc2e79",
    "SCPN-SYSTEMS-INTEGRATION/SCPN-SIC_emblem_white.svg": "1f9b999e5a01127a8b16aa477e8e20be797ff778d668ddb5dd0f7b1bbd54923e",
    "SCPN-SYSTEMS-INTEGRATION/SCPN-SIC_emblem_white_2048.png": "aae16c284bd442bae66d92a0c87fbd3d146e5dd9c2b6ca65fba41482346ea18d",
    "SCPN-SYSTEMS-INTEGRATION/SCPN-SIC_logo_color.svg": "cc6e01a039f05660b8582504cd0f4a7c2a007d643b0198559f602ba0b7cb648e",
    "SCPN-SYSTEMS-INTEGRATION/SCPN-SIC_logo_color_2048.png": "17426892e1059b08ce859d2637a947ba18b928309805ddcbc15abb9a41f17e87",
    "SCPN-SYSTEMS-INTEGRATION/SCPN-SIC_logo_white.svg": "5f554a9090c47337f66a88f2b9898d683e83969054648aba7ead2e35c9863d39",
    "SCPN-SYSTEMS-INTEGRATION/SCPN-SIC_logo_white_2048.png": "264caf8d4a8ef6ec011dd5bd35235434d64271cd8e8101b42429a6bdce8eb0a0",
}


def test_owner_brand_kit_is_unmodified_and_outside_the_agpl() -> None:
    """The owner's brand kit is byte for byte the kit and carries the owner's terms, not the AGPL."""
    root = Path(__file__).resolve().parents[1]
    kit = root / "docs" / "assets" / "brand"
    found = {
        path.relative_to(kit).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(kit.rglob("*"))
        if path.is_file()
    }
    assert found == _BRAND_KIT_SHA256

    annotations = tomllib.loads((root / "REUSE.toml").read_text(encoding="utf-8"))["annotations"]
    kit_entries = [entry for entry in annotations if entry["path"] == "docs/assets/brand/**"]
    assert len(kit_entries) == 1
    assert kit_entries[0]["precedence"] == "override"
    assert kit_entries[0]["SPDX-FileCopyrightText"] == "Miroslav Šotek <protoscience@anulum.li>"
    assert kit_entries[0]["SPDX-License-Identifier"] == "LicenseRef-Owner-Supplied-Emblem"
    terms = " ".join((root / "LICENSES" / "LicenseRef-Owner-Supplied-Emblem.txt").read_text(encoding="utf-8").split())
    assert "not licensed under the GNU Affero General Public License" in terms
    assert "copied unmodified" in terms


def test_only_the_oversized_brand_mark_is_exempt_from_the_large_file_hook() -> None:
    """The 500 KB hook keeps every other file; its single exception is the 879 KB ANULUM mark."""
    root = Path(__file__).resolve().parents[1]
    hooks = (root / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    assert hooks.count("- id: check-added-large-files") == 1
    block = re.search(
        r"- id: check-added-large-files\n\s+args: \[\"?--maxkb=500\"?\]\n\s+#[^\n]*\n\s+exclude: (\S+)\n",
        hooks,
    )
    assert block is not None
    assert block[1] == r"^docs/assets/brand/anulum_aaa_transparent\.png$"
    kit = root / "docs" / "assets" / "brand"
    oversized = sorted(
        path.relative_to(kit).as_posix()
        for path in kit.rglob("*")
        if path.is_file() and -(-path.stat().st_size // 1024) > 500
    )
    assert oversized == ["anulum_aaa_transparent.png"]
    assert re.fullmatch(block[1], "docs/assets/brand/anulum_aaa_transparent.png")
    assert not re.fullmatch(block[1], "docs/assets/brand/anulum_aaa.svg")
