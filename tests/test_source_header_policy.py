# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Source-header policy CLI tests.

"""Exercise the tracked source-header policy through real repository paths."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest

from tools import check_source_headers

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools/check_source_headers.py"
POLICY = ROOT / "tools/source_header_policy.toml"


def _write_policy(tmp_path: Path, text: str) -> Path:
    """Write a task-local policy variant while preserving the repository policy.

    Parameters
    ----------
    tmp_path : Path
        Isolated physical policy/source allocation outside the checkout.
    text : str
        Literal TOML declaration written unchanged.

    Returns
    -------
    Path
        Actual task-local policy file for native TOML/API execution.
    """
    policy_path = tmp_path / "source_header_policy.toml"
    policy_path.write_text(text, encoding="utf-8")
    return policy_path


def _policy_variant(tmp_path: Path, old: str, new: str) -> Path:
    """Change one asserted fragment of the live policy to exercise its public validation path.

    Parameters
    ----------
    tmp_path : Path
        Isolated physical policy/source allocation outside the checkout.
    old : str
        Asserted literal fragment of the maintained policy.
    new : str
        Replacement declaration used by the real public loader.

    Returns
    -------
    Path
        Actual task-local policy file for native TOML/API execution.
    """
    source = POLICY.read_text(encoding="utf-8")
    assert old in source
    return _write_policy(tmp_path, source.replace(old, new, 1))


def test_live_repository_source_header_policy_passes() -> None:
    """Every tracked path is classified and every enforced header is exact.

    Notes
    -----
    The maintained implementation is exercised without replacing its providers.
    """
    completed = subprocess.run(
        [sys.executable, str(TOOL), "--root", str(ROOT), "--policy", str(POLICY), "--json"],
        check=False,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout)
    assert completed.returncode == 0, payload["findings"][:10]
    assert payload["passed"] is True
    assert payload["classifications"].get("unclassified", 0) == 0


def test_policy_classifies_every_live_tracked_path() -> None:
    """A new file format cannot bypass enforcement or reviewed exemption.

    Notes
    -----
    The maintained implementation is exercised without replacing its providers.
    """
    policy = check_source_headers.load_policy(POLICY)
    dispositions = [check_source_headers.classify(path, policy)[0] for path in check_source_headers.tracked_paths(ROOT)]
    assert "unclassified" not in dispositions
    assert {"enforced", "exempt"}.issubset(dispositions)


def test_exact_headers_accept_directive_and_reject_identity_drift(tmp_path: Path) -> None:
    """The file-path gate accepts a shebang but rejects ASCII identity drift.

    Parameters
    ----------
    tmp_path : Path
        Isolated physical policy/source allocation outside the checkout.

    Notes
    -----
    The maintained implementation is exercised without replacing its providers.
    """
    relative = Path("probe.py")
    header = check_source_headers.expected_header(relative, "Header policy probe.")
    (tmp_path / relative).write_text("#!/usr/bin/env python3\n" + "\n".join(header) + "\n", encoding="utf-8")
    assert check_source_headers.header_finding(tmp_path, relative) is None

    drifted = (tmp_path / relative).read_text(encoding="utf-8").replace("Šotek", "Sotek", 1)
    (tmp_path / relative).write_text(drifted, encoding="utf-8")
    finding = check_source_headers.header_finding(tmp_path, relative)
    assert finding is not None
    assert finding.category == "header_mismatch"


@pytest.mark.parametrize("relative", [Path("probe.py"), Path("probe.lean"), Path("probe.html"), Path("probe.rs")])
@pytest.mark.parametrize(
    ("concepts", "code", "checked_in", "accepted"),
    [
        (2026, 2026, 2026, True),
        (2026, 2026, 2027, True),
        (2027, 2027, 2027, True),
        (2027, 2027, 2028, True),
        (2027, 2027, 2026, False),
        (2025, 2025, 2027, False),
        (2027, 2026, 2027, False),
        (2026, 2027, 2027, False),
    ],
)
def test_a_header_states_the_year_of_the_last_change(
    tmp_path: Path, relative: Path, concepts: int, code: int, checked_in: int, accepted: bool
) -> None:
    """Both lines state one year from 2026 to the year of the check, never a later one.

    Parameters
    ----------
    tmp_path : Path
        Isolated physical policy/source allocation outside the checkout.
    relative : Path
        File name whose suffix selects the format.
    concepts, code : int
        End years written into the two ownership lines.
    checked_in : int
        Year of the check.
    accepted : bool
        Whether the gate accepts the file.
    """
    written = [
        first if "© Concepts" in first else second
        for first, second in zip(
            check_source_headers.expected_header(relative, "Year probe.", year=concepts),
            check_source_headers.expected_header(relative, "Year probe.", year=code),
            strict=True,
        )
    ]
    (tmp_path / relative).write_text("\n".join([*written, ""]), encoding="utf-8")

    finding = check_source_headers.header_finding(tmp_path, relative, current_year=checked_in)

    assert (finding is None) is accepted
    if finding is not None:
        assert finding.category == "header_mismatch"


def test_the_command_judges_by_the_current_year(tmp_path: Path) -> None:
    """Without a stated year the rendered header and the check use the UTC year.

    Parameters
    ----------
    tmp_path : Path
        Isolated physical policy/source allocation outside the checkout.
    """
    relative = Path("probe.py")
    before = datetime.now(UTC).year
    rendered = check_source_headers.expected_header(relative, "Year probe.")
    after = datetime.now(UTC).year
    assert rendered[2] in {f"# © Concepts 1996–{year} Miroslav Šotek. All rights reserved." for year in (before, after)}

    (tmp_path / relative).write_text("\n".join([*rendered, ""]), encoding="utf-8")
    assert check_source_headers.header_finding(tmp_path, relative) is None
    early = check_source_headers.expected_header(relative, "Year probe.", year=after + 1)
    (tmp_path / relative).write_text("\n".join([*early, ""]), encoding="utf-8")
    assert check_source_headers.header_finding(tmp_path, relative) is not None


@pytest.mark.parametrize(
    ("relative", "first", "accepted"),
    [
        (Path("lock.yaml"), "---", True),
        (Path("lock.yml"), "---", True),
        (Path("lock.yaml"), "--- # lock", False),
        (Path("lock.yaml"), "---\n---", False),
        (Path("probe.toml"), "---", False),
        (Path("probe.py"), "---", False),
    ],
)
def test_only_yaml_may_open_with_a_document_marker(tmp_path: Path, relative: Path, first: str, accepted: bool) -> None:
    """One ``---`` may stand before the header of a YAML file and of no other file.

    Parameters
    ----------
    tmp_path : Path
        Isolated physical policy/source allocation outside the checkout.
    relative : Path
        File name whose suffix selects the format.
    first : str
        Text written before the header.
    accepted : bool
        Whether the gate accepts the file.
    """
    header = check_source_headers.expected_header(relative, "Lock of a package manager.")
    (tmp_path / relative).write_text("\n".join([first, *header, "key: value", ""]), encoding="utf-8")
    finding = check_source_headers.header_finding(tmp_path, relative)
    assert (finding is None) is accepted
    if finding is not None:
        assert finding.category == "header_mismatch"


@pytest.mark.parametrize("relative", [Path("probe.lean"), Path("probe.html"), Path("probe.rs")])
def test_format_native_headers_are_accepted(tmp_path: Path, relative: Path) -> None:
    """Lean, HTML, and slash-comment source headers retain native syntax.

    Parameters
    ----------
    tmp_path : Path
        Isolated physical policy/source allocation outside the checkout.
    relative : Path or str
        Native format or exact-path case declared by parametrization.

    Notes
    -----
    The maintained implementation is exercised without replacing its providers.
    """
    header = check_source_headers.expected_header(relative, "Format-native policy probe.")
    (tmp_path / relative).write_text("\n".join(header) + "\n", encoding="utf-8")
    assert check_source_headers.header_finding(tmp_path, relative) is None


@pytest.mark.parametrize(
    ("relative", "mutation"),
    [
        (Path("probe.lean"), lambda lines: []),
        (Path("probe.lean"), lambda lines: ["BROKEN", *lines[1:]]),
        (Path("probe.lean"), lambda lines: [*lines[:7], "wrong purpose", lines[8]]),
        (Path("probe.lean"), lambda lines: [*lines[:7], "SCPN Control — ", lines[8]]),
        (Path("probe.lean"), lambda lines: [*lines[:8], "BROKEN"]),
        (Path("probe.py"), lambda lines: []),
        (Path("probe.py"), lambda lines: ["BROKEN", *lines[1:]]),
        (Path("probe.py"), lambda lines: [*lines[:6], "# wrong purpose"]),
        (Path("probe.py"), lambda lines: [*lines[:6], "# SCPN Control — "]),
        (Path("probe.html"), lambda lines: [*lines[:6], "<!-- SCPN Control — purpose"]),
    ],
)
def test_malformed_native_headers_are_rejected(
    tmp_path: Path,
    relative: Path,
    mutation: Callable[[list[str]], list[str]],
) -> None:
    """Every semantic component of a format-native header is mandatory.

    Parameters
    ----------
    tmp_path : Path
        Isolated physical policy/source allocation outside the checkout.
    relative : Path or str
        Native format or exact-path case declared by parametrization.
    mutation : Callable[[list[str]], list[str]]
        Header-line transformation that creates the selected semantic defect.

    Notes
    -----
    The maintained implementation is exercised without replacing its providers.
    """
    lines = check_source_headers.expected_header(relative, "Format-native policy probe.")
    malformed = mutation(lines)
    (tmp_path / relative).write_text("\n".join(malformed) + "\n", encoding="utf-8")
    finding = check_source_headers.header_finding(tmp_path, relative)
    assert finding is not None
    assert finding.category == "header_mismatch"


def test_non_utf8_enforced_source_is_rejected(tmp_path: Path) -> None:
    """An enforced source file cannot bypass the contract with binary bytes.

    Parameters
    ----------
    tmp_path : Path
        Isolated physical policy/source allocation outside the checkout.

    Notes
    -----
    The maintained implementation is exercised without replacing its providers.
    """
    relative = Path("probe.py")
    (tmp_path / relative).write_bytes(b"\xff\xfe")
    finding = check_source_headers.header_finding(tmp_path, relative)
    assert finding is not None
    assert finding.category == "non_utf8_enforced"


@pytest.mark.parametrize(
    ("policy_text", "message"),
    [
        ('schema = "wrong"\n[enforced]\nsuffixes = []\nnames = []\n', "unsupported"),
        ('schema = "scpn-control.source-header-policy.v1"\n', "[enforced]"),
        (
            'schema = "scpn-control.source-header-policy.v1"\n'
            'exemptions = ["invalid"]\n[enforced]\nsuffixes = []\nnames = []\n',
            "TOML table",
        ),
        (
            'schema = "scpn-control.source-header-policy.v1"\n'
            "[enforced]\nsuffixes = []\nnames = []\n"
            '[[exemptions]]\ncategory = ""\nreason = "A sufficiently specific reviewed reason."\n',
            "category",
        ),
        (
            'schema = "scpn-control.source-header-policy.v1"\n'
            "[enforced]\nsuffixes = []\nnames = []\n"
            '[[exemptions]]\ncategory = "probe"\nreason = "too short"\n',
            "specific reason",
        ),
        (
            'schema = "scpn-control.source-header-policy.v1"\n'
            '[enforced]\nsuffixes = [".py"]\nnames = []\n'
            '[[exemptions]]\ncategory = "probe"\nreason = "A sufficiently specific reviewed reason."\n'
            'suffixes = [".PY"]\n',
            "overlapping",
        ),
        (
            'schema = "scpn-control.source-header-policy.v1"\n'
            '[enforced]\nsuffixes = []\nnames = ["Makefile"]\n'
            '[[exemptions]]\ncategory = "probe"\nreason = "A sufficiently specific reviewed reason."\n'
            'names = ["Makefile"]\n',
            "overlapping",
        ),
    ],
)
def test_invalid_policy_contracts_fail_closed(tmp_path: Path, policy_text: str, message: str) -> None:
    """Malformed, vague, and overlapping policy entries are rejected.

    Parameters
    ----------
    tmp_path : Path
        Isolated physical policy/source allocation outside the checkout.
    policy_text : str
        Literal malformed or conflicting TOML declaration.
    message : str
        Expected public validation diagnostic fragment.

    Notes
    -----
    The maintained implementation is exercised without replacing its providers.
    """
    with pytest.raises(ValueError, match=message):
        check_source_headers.load_policy(_write_policy(tmp_path, policy_text))


def test_live_audit_reports_real_unclassified_format(tmp_path: Path) -> None:
    """Removing a reviewed live suffix makes its tracked files fail closed.

    Parameters
    ----------
    tmp_path : Path
        Isolated physical policy/source allocation outside the checkout.

    Notes
    -----
    The maintained implementation is exercised without replacing its providers.
    """
    policy_path = _policy_variant(tmp_path, '".png", ".pub", ".svg"', '".png", ".svg"')
    result = check_source_headers.audit(ROOT, policy_path)
    assert result["passed"] is False
    assert result["classifications"]["unclassified"] > 0
    assert any(finding["category"] == "unclassified" for finding in result["findings"])


def test_live_audit_reports_real_header_mismatch(tmp_path: Path) -> None:
    """Moving tracked prose into enforced scope exposes its missing source header.

    Parameters
    ----------
    tmp_path : Path
        Isolated physical policy/source allocation outside the checkout.

    Notes
    -----
    The maintained implementation is exercised without replacing its providers.
    """
    source = POLICY.read_text(encoding="utf-8")
    source = source.replace('  ".js",\n', '  ".js",\n  ".md",\n', 1)
    source = source.replace('suffixes = [".bib", ".md", ".tex"]', 'suffixes = [".bib", ".tex"]', 1)
    result = check_source_headers.audit(ROOT, _write_policy(tmp_path, source))
    assert result["passed"] is False
    assert any(finding["category"] == "header_mismatch" for finding in result["findings"])


def test_cli_modes_report_pass_failure_and_policy_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The public entry point exposes stable success, finding, JSON, and error modes.

    Parameters
    ----------
    tmp_path : Path
        Isolated physical policy/source allocation outside the checkout.
    capsys : pytest.CaptureFixture[str]
        Capture of the actual public entry-point stdout and stderr.

    Notes
    -----
    The maintained implementation is exercised without replacing its providers.
    """
    assert check_source_headers.main(["--root", str(ROOT), "--policy", str(POLICY)]) == 0
    assert capsys.readouterr().out == "Source-header policy passed\n"

    assert check_source_headers.main(["--root", str(ROOT), "--policy", str(POLICY), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True

    unclassified = _policy_variant(tmp_path, '".png", ".pub", ".svg"', '".png", ".svg"')
    assert check_source_headers.main(["--root", str(ROOT), "--policy", str(unclassified)]) == 1
    assert ": unclassified: no policy entry" in capsys.readouterr().err

    invalid = _write_policy(tmp_path, 'schema = "wrong"\n')
    assert check_source_headers.main(["--root", str(ROOT), "--policy", str(invalid)]) == 2
    assert "source-header policy error: unsupported" in capsys.readouterr().err


def test_help_is_side_effect_free(tmp_path: Path) -> None:
    """The CLI help path writes no report or repository artefact.

    Parameters
    ----------
    tmp_path : Path
        Isolated physical policy/source allocation outside the checkout.

    Notes
    -----
    The maintained implementation is exercised without replacing its providers.
    """
    before = tuple(tmp_path.iterdir())
    completed = subprocess.run(
        [sys.executable, str(TOOL), "--help"],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0
    assert "reviewed format exemptions" in completed.stdout
    assert tuple(tmp_path.iterdir()) == before


@pytest.mark.parametrize(
    "relative",
    [
        "input.tglf",
        "out.tglf.grid",
        "out.tglf.scalar_saturation_parameters",
        "out.tglf.sum_flux_spectrum",
        "input.tglf.gen",
        "out.tglf.gbflux",
        "out.tglf.ky_spectrum",
        "out.tglf.eigenvalue_spectrum",
        "input.tglf.license",
        "out.tglf.grid.license",
        "out.tglf.scalar_saturation_parameters.license",
        "out.tglf.sum_flux_spectrum.license",
        "input.tglf.gen.license",
        "out.tglf.gbflux.license",
        "out.tglf.ky_spectrum.license",
        "out.tglf.eigenvalue_spectrum.license",
        "provenance.json.license",
    ],
)
def test_captured_tglf_exemption_does_not_admit_unrelated_same_name(relative: str) -> None:
    """The live policy admits only the captured fixture path, not same-name files elsewhere.

    Parameters
    ----------
    relative : Path or str
        Native format or exact-path case declared by parametrization.

    Notes
    -----
    The maintained implementation is exercised without replacing its providers.
    """
    policy = check_source_headers.load_policy(POLICY)
    captured = Path("tests/data/tglf/default") / relative
    assert (ROOT / captured).is_file()
    assert check_source_headers.classify(captured, policy)[0] == "exempt"
    assert check_source_headers.classify(Path("unrelated") / relative, policy)[0] == "unclassified"
    assert check_source_headers.classify(Path(relative), policy)[0] == "unclassified"


@pytest.mark.parametrize("relative", ["../input.tglf", "/tmp/input.tglf", "tests//input.tglf", ""])
def test_invalid_exact_exemption_path_is_rejected(tmp_path: Path, relative: str) -> None:
    """Scope must be canonical repository-relative paths, without traversal or implicit normalisation.

    Parameters
    ----------
    tmp_path : Path
        Isolated physical policy/source allocation outside the checkout.
    relative : Path or str
        Native format or exact-path case declared by parametrization.

    Notes
    -----
    The maintained implementation is exercised without replacing its providers.
    """
    text = POLICY.read_text().replace('"tests/data/tglf/default/input.tglf"', json.dumps(relative), 1)
    with pytest.raises(ValueError, match="exact relative POSIX path"):
        check_source_headers.load_policy(_write_policy(tmp_path, text))
