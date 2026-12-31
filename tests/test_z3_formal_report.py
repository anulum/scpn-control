# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Z3 formal report I/O, schema validation and markdown branches

"""Schema, validation and rendering branches of the Z3 formal-report evidence I/O.

Covers the solver-label degradation when z3 is absent, the JSON/Markdown
round-trip through :func:`verify_z3_formal_contracts` and
:func:`write_z3_formal_report`, the markdown renderer for blocked and
counterexample reports, and the single-field tampering rejections of the
schema-versioned Z3 formal report (top-level, section-solver consistency,
structural, and violation-record checks).
"""

from __future__ import annotations

import builtins
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

from scpn_control.scpn.formal_verification import EventuallyFires, FormalViolation, NeverCoMarked
from scpn_control.scpn.structure import StochasticPetriNet
from scpn_control.scpn.z3_formal_report import (
    Z3FormalVerificationReport,
    _render_markdown,
    _z3_solver_label,
    build_blocked_z3_formal_report_payload,
    build_z3_formal_report_payload,
    load_z3_formal_report,
    validate_z3_formal_report_payload,
    verify_z3_formal_contracts,
    write_z3_formal_report,
)
from scpn_control.scpn.z3_model_checking import Z3ModelCheckingReport

requires_z3 = pytest.mark.skipif(importlib.util.find_spec("z3") is None, reason="z3-solver optional dependency absent")


def _transfer_net() -> StochasticPetriNet:
    """Return a net whose one transition moves one token."""
    net = StochasticPetriNet()
    net.add_place("source", initial_tokens=1.0)
    net.add_place("sink", initial_tokens=0.0)
    net.add_transition("move", threshold=1.0)
    net.add_arc("source", "move", weight=1.0)
    net.add_arc("move", "sink", weight=1.0)
    net.compile()
    return net


def _block_z3_import(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every import of z3 fail as on a host without it."""
    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        """Import everything but z3."""
        if name == "z3":
            raise ModuleNotFoundError("No module named 'z3'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)


def _reseal(payload: dict[str, Any]) -> dict[str, Any]:
    """Recompute the payload digest exactly as :func:`_payload_digest` does."""
    import hashlib

    canonical = dict(payload)
    canonical.pop("payload_sha256", None)
    blob = json.dumps(canonical, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode("utf-8")
    payload["payload_sha256"] = hashlib.sha256(blob).hexdigest()
    return payload


def _valid_pass_payload() -> dict[str, Any]:
    """Return the payload of a report whose two sections hold."""
    return build_z3_formal_report_payload(
        Z3FormalVerificationReport(
            holds=True,
            backend="z3",
            max_depth=2,
            safety=Z3ModelCheckingReport(True, "z3", 2, "unsat", [], ["marking_bounds"]),
            temporal=Z3ModelCheckingReport(True, "z3", 2, "unsat", [], ["response_ok"]),
        )
    )


def _valid_fail_payload() -> dict[str, Any]:
    """Return the payload of a report with one counterexample."""
    violation = FormalViolation(
        property_name="unsafe_bound",
        message="sink exceeds admitted control envelope",
        marking={"sink": 1.0},
        path=["move"],
        place="sink",
    )
    return build_z3_formal_report_payload(
        Z3FormalVerificationReport(
            holds=False,
            backend="z3",
            max_depth=2,
            safety=Z3ModelCheckingReport(False, "z3", 2, "sat", [violation], ["unsafe_bound"]),
            temporal=Z3ModelCheckingReport(True, "z3", 2, "unsat", [], ["response_ok"]),
        )
    )


def _fail_with_violation(mutate: Any) -> dict[str, Any]:
    """Return a failed report, changed and sealed again."""
    payload = _valid_fail_payload()
    mutate(payload["safety"]["violations"])
    return _reseal(payload)


def test_solver_label_degrades_when_z3_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without z3 the label says that the solver is unavailable."""
    _block_z3_import(monkeypatch)
    assert _z3_solver_label() == "z3-solver unavailable"


@requires_z3
def test_verify_write_and_load_round_trip(tmp_path: Path) -> None:
    """A report written from a real run loads and validates unchanged."""
    report = verify_z3_formal_contracts(
        _transfer_net(),
        max_depth=2,
        marking_bounds={"sink": (0.0, 1.0)},
    )
    json_path = tmp_path / "z3_formal.json"
    markdown_path = tmp_path / "z3_formal.md"
    write_z3_formal_report(report, json_path=json_path, markdown_path=markdown_path)
    payload = load_z3_formal_report(json_path)
    assert payload["status"] in {"pass", "fail"}
    assert payload["solver"].startswith("z3-solver ")
    assert validate_z3_formal_report_payload(payload) == payload
    assert markdown_path.read_text(encoding="utf-8").startswith("# SCPN Z3 Formal Verification Report")


def test_markdown_renders_blocked_report_reason() -> None:
    """The page of a blocked report gives the reason and no proof section."""
    payload = build_blocked_z3_formal_report_payload("z3 unavailable in deployment image")
    markdown = _render_markdown(payload)
    assert "Reason: z3 unavailable in deployment image" in markdown
    assert "## Safety" not in markdown


def test_markdown_renders_counterexample_section() -> None:
    """The page of a failed report shows the property and the path of its counterexample."""
    markdown = _render_markdown(_valid_fail_payload())
    assert "## Counterexamples" in markdown
    assert "`unsafe_bound`" in markdown
    assert "path=['move']" in markdown


def test_load_rejects_non_object_payload(tmp_path: Path) -> None:
    """A file whose JSON is no object is refused."""
    from scpn_control.scpn.z3_formal_report import load_z3_formal_report

    path = tmp_path / "array-report.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a JSON object"):
        load_z3_formal_report(path)


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("schema_version", "scpn-control.z3-formal-report.v0", "schema_version is unsupported"),
        ("schema_version", "scpn-control.z3-formal-report.v1", "schema_version is unsupported"),
        ("max_depth", -1, "max_depth must be non-negative"),
        ("checked_specs", ["marking_bounds", "marking_bounds"], "checked_specs must be unique"),
        ("payload_sha256", "abc", "payload_sha256 must be a SHA-256 hex digest"),
    ],
)
def test_validator_rejects_top_level_tampering_before_digest(field: str, value: Any, match: str) -> None:
    """A wrong field at the top is named before the digest is compared."""
    payload = _valid_pass_payload()
    payload[field] = value
    with pytest.raises(ValueError, match=match):
        validate_z3_formal_report_payload(payload)


@pytest.mark.parametrize(
    ("solver_status", "holds", "match"),
    [
        ("unsat", False, "unsat section must hold"),
        ("sat", False, "sat section must carry counterexample violations"),
        ("unknown", True, "unknown section must not hold"),
    ],
)
def test_validator_rejects_section_solver_inconsistency(solver_status: str, holds: bool, match: str) -> None:
    """The status of the solver and the result of a section fit each other."""
    payload = _valid_pass_payload()
    payload["safety"]["solver_status"] = solver_status
    payload["safety"]["holds"] = holds
    _reseal(payload)
    with pytest.raises(ValueError, match=match):
        validate_z3_formal_report_payload(payload)


@pytest.mark.parametrize(
    ("section_name", "solver_status", "holds", "checked_specs", "carry_violation", "match"),
    [
        ("safety", "mixed", True, ["marking_bounds", "second"], False, "one counterexample query"),
        ("temporal", "not-run", False, [], False, "must hold vacuously"),
        ("temporal", "not-run", True, ["response_ok"], False, "must not carry checked specs"),
        ("temporal", "not-run", True, [], True, "must not carry violations"),
        ("temporal", "unknown", True, ["response_ok"], False, "unknown section must not hold"),
        ("temporal", "unknown", False, ["response_ok"], True, "unknown section must not carry violations"),
        ("temporal", "mixed", True, ["response_ok"], False, "at least two checked specs"),
        ("temporal", "sat", True, ["response_ok"], True, "holding section must not carry violations"),
        ("temporal", "sat", False, ["response_ok"], False, "non-holding solver result must carry a violation"),
    ],
)
def test_validator_rejects_v2_solver_aggregate_inconsistency(
    section_name: str,
    solver_status: str,
    holds: bool,
    checked_specs: list[str],
    carry_violation: bool,
    match: str,
) -> None:
    """Status, result, checks and violations of a section fit one another."""
    payload = _valid_pass_payload()
    section = payload[section_name]
    section["solver_status"] = solver_status
    section["holds"] = holds
    section["checked_specs"] = checked_specs
    section["violations"] = _valid_fail_payload()["safety"]["violations"] if carry_violation else []
    _reseal(payload)

    with pytest.raises(ValueError, match=match):
        validate_z3_formal_report_payload(payload)


def test_validator_accepts_unknown_temporal_solver_as_fail_closed() -> None:
    """A question that the solver leaves open makes the report fail, without a counterexample."""
    payload = build_z3_formal_report_payload(
        Z3FormalVerificationReport(
            holds=False,
            backend="z3",
            max_depth=2,
            safety=Z3ModelCheckingReport(True, "z3", 2, "unsat", [], ["marking_bounds"]),
            temporal=Z3ModelCheckingReport(False, "z3", 2, "unknown", [], ["response_unknown"]),
        )
    )

    assert payload["status"] == "fail"
    assert payload["temporal"]["solver_status"] == "unknown"
    assert payload["temporal"]["violations"] == []


def test_validator_rejects_section_with_empty_checked_spec() -> None:
    """A section does not list a check without a name."""
    payload = _valid_pass_payload()
    payload["safety"]["checked_specs"] = ["marking_bounds", ""]
    # keep the top-level list non-empty and valid so the section check is reached
    payload["checked_specs"] = ["marking_bounds", "response_ok"]
    _reseal(payload)
    with pytest.raises(ValueError, match="checked_specs must contain non-empty strings"):
        validate_z3_formal_report_payload(payload)


def test_validator_rejects_top_level_holds_inconsistent_with_sections() -> None:
    """The verdict at the top is that of the two sections together."""
    payload = _valid_fail_payload()
    payload["safety"]["solver_status"] = "unsat"
    payload["safety"]["holds"] = True
    payload["safety"]["violations"] = []
    _reseal(payload)
    with pytest.raises(ValueError, match="holds must match safety and temporal sections"):
        validate_z3_formal_report_payload(payload)


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda p: p.__setitem__("safety", 42), "safety section must be an object"),
        (lambda p: p["safety"].__setitem__("backend", "smt"), "safety backend must be 'z3'"),
        (lambda p: p["safety"].__setitem__("holds", "yes"), "safety holds must be a boolean"),
        (lambda p: p["safety"].__setitem__("violations", "none"), "safety violations must be a list"),
        (lambda p: p["safety"].__setitem__("checked_specs", "all"), "safety checked_specs must be a list"),
    ],
)
def test_validator_rejects_section_structural_tampering(mutate: Any, match: str) -> None:
    """A section with a missing, foreign or mistyped field is refused."""
    payload = _valid_pass_payload()
    mutate(payload)
    _reseal(payload)
    with pytest.raises(ValueError, match=match):
        validate_z3_formal_report_payload(payload)


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda v: v.__setitem__(0, 42), "violation must be an object"),
        (lambda v: v[0].pop("transition"), "violation missing fields"),
        (lambda v: v[0].__setitem__("property_name", ""), "violation property_name must be a non-empty string"),
        (lambda v: v[0].__setitem__("message", ""), "violation message must be a non-empty string"),
        (lambda v: v[0].__setitem__("marking", "n/a"), "violation marking must be an object"),
        (lambda v: v[0].__setitem__("marking", {"": 1.0}), "violation marking keys must be non-empty strings"),
        (
            lambda v: v[0].__setitem__("marking", {"sink": "many"}),
            "violation marking values must be finite numbers",
        ),
        (lambda v: v[0].__setitem__("path", [""]), "violation path must contain transition-name strings"),
        (lambda v: v[0].__setitem__("place", 5), "violation place must be null or a non-empty string"),
    ],
)
def test_validator_rejects_violation_record_tampering(mutate: Any, match: str) -> None:
    """A counterexample with a missing or mistyped field is refused."""
    payload = _fail_with_violation(mutate)
    with pytest.raises(ValueError, match=match):
        validate_z3_formal_report_payload(payload)


def test_validator_refuses_infinity_that_another_writer_has_sealed() -> None:
    """Its digest fits the text with ``Infinity`` in it, but that text is not JSON."""
    payload = _valid_fail_payload()
    payload["safety"]["violations"][0]["marking"] = {"sink": float("inf")}
    del payload["payload_sha256"]
    text = json.dumps(payload, separators=(",", ":"), sort_keys=True, allow_nan=True)
    payload["payload_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    with pytest.raises(ValueError, match="not JSON compliant"):
        validate_z3_formal_report_payload(payload)


def _reseal_z3_report_payload(payload: dict[str, object]) -> dict[str, object]:
    """Return the payload with the digest of its present content."""
    canonical = dict(payload)
    canonical.pop("payload_sha256", None)
    blob = json.dumps(canonical, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode("utf-8")
    payload["payload_sha256"] = hashlib.sha256(blob).hexdigest()
    return payload


def test_load_z3_formal_report_rejects_unknown_section_with_violations(tmp_path: Path) -> None:
    """A section that the solver left open carries no counterexample."""
    path = tmp_path / "unknown-section-violation-z3-report.json"
    report = Z3FormalVerificationReport(
        holds=False,
        backend="z3",
        max_depth=2,
        safety=Z3ModelCheckingReport(False, "z3", 2, "unknown", [], ["marking_bounds"]),
        temporal=Z3ModelCheckingReport(True, "z3", 2, "unsat", [], ["response_ok"]),
    )
    payload = build_z3_formal_report_payload(report)
    payload["safety"]["violations"] = [
        {
            "marking": {"sink": 1.0},
            "message": "unknown section cannot carry counterexamples",
            "path": ["move"],
            "place": "sink",
            "property_name": "unsafe_bound",
            "transition": None,
        }
    ]
    _reseal_z3_report_payload(payload)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unknown section must not carry violations"):
        load_z3_formal_report(path)


def test_load_z3_formal_report_rejects_pass_report_with_unavailable_solver(tmp_path: Path) -> None:
    """Nothing passes without a solver."""
    path = tmp_path / "pass-unavailable-solver-z3-report.json"
    report = Z3FormalVerificationReport(
        holds=True,
        backend="z3",
        max_depth=2,
        safety=Z3ModelCheckingReport(True, "z3", 2, "unsat", [], ["marking_bounds"]),
        temporal=Z3ModelCheckingReport(True, "z3", 2, "unsat", [], ["response_ok"]),
    )
    payload = build_z3_formal_report_payload(report)
    payload["solver"] = "z3-solver unavailable"
    _reseal_z3_report_payload(payload)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unavailable.*blocked"):
        load_z3_formal_report(path)


def test_load_z3_formal_report_rejects_pass_report_with_non_z3_solver(tmp_path: Path) -> None:
    """The report of another solver is refused."""
    path = tmp_path / "pass-non-z3-solver-report.json"
    report = Z3FormalVerificationReport(
        holds=True,
        backend="z3",
        max_depth=2,
        safety=Z3ModelCheckingReport(True, "z3", 2, "unsat", [], ["marking_bounds"]),
        temporal=Z3ModelCheckingReport(True, "z3", 2, "unsat", [], ["response_ok"]),
    )
    payload = build_z3_formal_report_payload(report)
    payload["solver"] = "foreign-smt 1.0"
    _reseal_z3_report_payload(payload)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="solver.*z3-solver"):
        load_z3_formal_report(path)


@requires_z3
def test_z3_formal_report_writer_publishes_json_and_markdown(tmp_path: Path) -> None:
    """One call writes the JSON and the page, and the page names the digest."""
    report = verify_z3_formal_contracts(
        _transfer_net(),
        max_depth=2,
        marking_bounds={"source": (0.0, 1.0), "sink": (0.0, 1.0)},
        temporal_specs=[EventuallyFires("move_eventually_fires", "move")],
    )
    json_path = tmp_path / "formal_z3.json"
    markdown_path = tmp_path / "formal_z3.md"

    write_z3_formal_report(report, json_path=json_path, markdown_path=markdown_path)

    assert report.holds is True
    assert report.temporal.solver_status == "sat"
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "scpn-control.z3-formal-report.v2"
    assert payload["status"] == "pass"
    assert payload["checked_specs"] == ["marking_bounds", "move_eventually_fires"]
    assert validate_z3_formal_report_payload(payload) == payload
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "# SCPN Z3 Formal Verification Report" in markdown
    assert "bounded SMT evidence" in markdown
    assert payload["payload_sha256"] in markdown


@requires_z3
def test_z3_formal_report_preserves_mixed_temporal_solver_outcomes() -> None:
    """Checks that end in different ways are reported as mixed."""
    report = verify_z3_formal_contracts(
        _transfer_net(),
        max_depth=2,
        marking_bounds={"source": (0.0, 1.0), "sink": (0.0, 1.0)},
        temporal_specs=[
            EventuallyFires("move_eventually_fires", "move"),
            NeverCoMarked("source_sink_exclusive", "source", "sink", threshold=0.5),
        ],
    )
    payload = build_z3_formal_report_payload(report)

    assert report.holds is True
    assert report.temporal.solver_status == "mixed"
    assert payload["temporal"]["solver_status"] == "mixed"
    assert "Aggregate solver status: `mixed`" in _render_markdown(payload)


@requires_z3
def test_z3_formal_report_marks_empty_temporal_section_not_run() -> None:
    """Without temporal checks the section says that nothing ran."""
    report = verify_z3_formal_contracts(
        _transfer_net(),
        max_depth=2,
        marking_bounds={"source": (0.0, 1.0), "sink": (0.0, 1.0)},
    )
    payload = build_z3_formal_report_payload(report)

    assert payload["temporal"]["solver_status"] == "not-run"
    assert payload["temporal"]["holds"] is True
    assert payload["temporal"]["checked_specs"] == []


def test_load_z3_formal_report_rejects_duplicate_json_keys(tmp_path: Path) -> None:
    """A key that stands twice in an object is refused."""
    path = tmp_path / "duplicate-z3-report.json"
    path.write_text('{"status": "pass", "status": "fail"}', encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate JSON key: status"):
        load_z3_formal_report(path)


def test_load_z3_formal_report_rejects_unknown_top_level_fields(tmp_path: Path) -> None:
    """A field that the schema does not know is refused at the top."""
    path = tmp_path / "unknown-z3-report-field.json"
    payload = build_blocked_z3_formal_report_payload("z3 unavailable in fixture")
    payload["foreign_attestation"] = "unrelated-proof-engine"
    _reseal_z3_report_payload(payload)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unknown fields"):
        load_z3_formal_report(path)


def test_load_z3_formal_report_rejects_unknown_proof_section_fields(tmp_path: Path) -> None:
    """A field that the schema does not know is refused in a section."""
    path = tmp_path / "unknown-z3-section-field.json"
    report = Z3FormalVerificationReport(
        holds=True,
        backend="z3",
        max_depth=2,
        safety=Z3ModelCheckingReport(True, "z3", 2, "unsat", [], ["marking_bounds"]),
        temporal=Z3ModelCheckingReport(True, "z3", 2, "unsat", [], ["move_eventually_fires"]),
    )
    payload = build_z3_formal_report_payload(report)
    payload["safety"]["foreign_bound"] = "unsafe-padding"
    _reseal_z3_report_payload(payload)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="safety.*unknown fields"):
        load_z3_formal_report(path)


def test_load_z3_formal_report_rejects_unknown_violation_fields(tmp_path: Path) -> None:
    """A field that the schema does not know is refused in a counterexample."""
    path = tmp_path / "unknown-z3-violation-field.json"
    violation = FormalViolation(
        property_name="unsafe_bound",
        message="sink exceeds admitted control envelope",
        marking={"sink": 1.0},
        path=["move"],
        place="sink",
    )
    report = Z3FormalVerificationReport(
        holds=False,
        backend="z3",
        max_depth=2,
        safety=Z3ModelCheckingReport(False, "z3", 2, "sat", [violation], ["unsafe_bound"]),
        temporal=Z3ModelCheckingReport(True, "z3", 2, "unsat", [], ["response_ok"]),
    )
    payload = build_z3_formal_report_payload(report)
    payload["safety"]["violations"][0]["foreign_counterexample"] = "padded-proof"
    _reseal_z3_report_payload(payload)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="violation.*unknown fields"):
        load_z3_formal_report(path)


def test_load_z3_formal_report_rejects_sat_section_that_claims_hold(tmp_path: Path) -> None:
    """A safety section with a counterexample found does not hold."""
    path = tmp_path / "sat-section-holds-z3-report.json"
    report = Z3FormalVerificationReport(
        holds=True,
        backend="z3",
        max_depth=2,
        safety=Z3ModelCheckingReport(True, "z3", 2, "unsat", [], ["marking_bounds"]),
        temporal=Z3ModelCheckingReport(True, "z3", 2, "unsat", [], ["response_ok"]),
    )
    payload = build_z3_formal_report_payload(report)
    payload["safety"]["solver_status"] = "sat"
    _reseal_z3_report_payload(payload)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="sat.*must not hold"):
        load_z3_formal_report(path)


def test_load_z3_formal_report_rejects_unsat_section_with_violations(tmp_path: Path) -> None:
    """A section without a solution carries no counterexample."""
    path = tmp_path / "unsat-section-violation-z3-report.json"
    report = Z3FormalVerificationReport(
        holds=True,
        backend="z3",
        max_depth=2,
        safety=Z3ModelCheckingReport(True, "z3", 2, "unsat", [], ["marking_bounds"]),
        temporal=Z3ModelCheckingReport(True, "z3", 2, "unsat", [], ["response_ok"]),
    )
    payload = build_z3_formal_report_payload(report)
    payload["safety"]["violations"] = [
        {
            "marking": {"sink": 1.0},
            "message": "unsat section cannot carry counterexamples",
            "path": ["move"],
            "place": "sink",
            "property_name": "unsafe_bound",
            "transition": None,
        }
    ]
    _reseal_z3_report_payload(payload)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unsat.*must not carry violations"):
        load_z3_formal_report(path)


def test_load_z3_formal_report_rejects_blocked_report_with_proof_depth(tmp_path: Path) -> None:
    """A blocked report claims no depth."""
    path = tmp_path / "blocked-proof-depth-z3-report.json"
    payload = build_blocked_z3_formal_report_payload("z3 unavailable in fixture")
    payload["max_depth"] = 2
    _reseal_z3_report_payload(payload)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="blocked.*max_depth"):
        load_z3_formal_report(path)


def test_load_z3_formal_report_rejects_blocked_report_with_proof_specs(tmp_path: Path) -> None:
    """A blocked report claims no checks."""
    path = tmp_path / "blocked-proof-specs-z3-report.json"
    payload = build_blocked_z3_formal_report_payload("z3 unavailable in fixture")
    payload["checked_specs"] = ["marking_bounds"]
    _reseal_z3_report_payload(payload)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="blocked.*checked_specs"):
        load_z3_formal_report(path)


def test_load_z3_formal_report_rejects_blocked_report_with_live_solver_label(tmp_path: Path) -> None:
    """A blocked report names no solver that ran."""
    path = tmp_path / "blocked-live-solver-z3-report.json"
    payload = build_blocked_z3_formal_report_payload("z3 unavailable in fixture")
    payload["solver"] = "z3-solver 4.16.0"
    _reseal_z3_report_payload(payload)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="blocked.*solver"):
        load_z3_formal_report(path)


def test_load_z3_formal_report_rejects_duplicate_section_checked_specs(tmp_path: Path) -> None:
    """A section names each check once."""
    path = tmp_path / "duplicate-section-spec-z3-report.json"
    report = Z3FormalVerificationReport(
        holds=True,
        backend="z3",
        max_depth=2,
        safety=Z3ModelCheckingReport(True, "z3", 2, "unsat", [], ["marking_bounds"]),
        temporal=Z3ModelCheckingReport(True, "z3", 2, "unsat", [], ["response_ok"]),
    )
    payload = build_z3_formal_report_payload(report)
    payload["temporal"]["checked_specs"] = ["response_ok", "response_ok"]
    _reseal_z3_report_payload(payload)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="temporal.*checked_specs.*unique"):
        load_z3_formal_report(path)


def test_load_z3_formal_report_rejects_empty_section_checked_spec(tmp_path: Path) -> None:
    """A section that ran names each of its checks."""
    path = tmp_path / "empty-section-spec-z3-report.json"
    report = Z3FormalVerificationReport(
        holds=True,
        backend="z3",
        max_depth=2,
        safety=Z3ModelCheckingReport(True, "z3", 2, "unsat", [], ["marking_bounds"]),
        temporal=Z3ModelCheckingReport(True, "z3", 2, "unsat", [], ["response_ok"]),
    )
    payload = build_z3_formal_report_payload(report)
    payload["temporal"]["checked_specs"] = ["response_ok", ""]
    payload["checked_specs"] = ["marking_bounds", "response_ok", ""]
    _reseal_z3_report_payload(payload)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="checked_specs.*non-empty"):
        load_z3_formal_report(path)


def test_z3_formal_payload_records_fail_closed_counterexample_evidence() -> None:
    """A counterexample makes the whole report fail and stays in it."""
    violation = FormalViolation(
        property_name="unsafe_bound",
        message="sink exceeds admitted control envelope",
        marking={"sink": 1.0},
        path=["move"],
        place="sink",
    )
    report = Z3FormalVerificationReport(
        holds=False,
        backend="z3",
        max_depth=2,
        safety=Z3ModelCheckingReport(False, "z3", 2, "sat", [violation], ["unsafe_bound"]),
        temporal=Z3ModelCheckingReport(True, "z3", 2, "unsat", [], ["response_ok"]),
    )

    payload = build_z3_formal_report_payload(report)

    assert payload["status"] == "fail"
    assert payload["holds"] is False
    assert payload["checked_specs"] == ["marking_bounds", "unsafe_bound", "response_ok"]
    assert payload["safety"]["violations"][0]["path"] == ["move"]
    assert validate_z3_formal_report_payload(payload) == payload


@requires_z3
def test_z3_formal_report_validator_rejects_tampered_checked_specs(tmp_path: Path) -> None:
    """Checks changed after sealing no longer fit the digest."""
    report = verify_z3_formal_contracts(
        _transfer_net(),
        max_depth=2,
        marking_bounds={"source": (0.0, 1.0), "sink": (0.0, 1.0)},
        temporal_specs=[EventuallyFires("move_eventually_fires", "move")],
    )
    json_path = tmp_path / "formal_z3.json"
    markdown_path = tmp_path / "formal_z3.md"
    write_z3_formal_report(report, json_path=json_path, markdown_path=markdown_path)
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    payload["checked_specs"] = ["marking_bounds"]

    with pytest.raises(ValueError, match="payload_sha256"):
        validate_z3_formal_report_payload(payload)


def test_z3_formal_report_validator_rejects_inconsistent_safety_case_payloads() -> None:
    """Fields changed after sealing no longer fit the digest."""
    valid = build_blocked_z3_formal_report_payload("z3-solver unavailable")

    tampered = dict(valid)
    tampered["status"] = "pass"
    tampered["holds"] = False
    tampered["safety"] = {}
    tampered["temporal"] = {}
    tampered.pop("reason")
    tampered["payload_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="payload_sha256"):
        validate_z3_formal_report_payload(tampered)

    blocked_with_sections = dict(valid)
    blocked_with_sections["safety"] = {"holds": False}
    blocked_with_sections["payload_sha256"] = build_blocked_z3_formal_report_payload("z3-solver unavailable")[
        "payload_sha256"
    ]
    with pytest.raises(ValueError, match="payload_sha256"):
        validate_z3_formal_report_payload(blocked_with_sections)


def _refresh_z3_payload_digest(payload: dict[str, object]) -> dict[str, object]:
    """Return the payload with the digest of its present content."""
    canonical = dict(payload)
    canonical.pop("payload_sha256", None)
    blob = json.dumps(canonical, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode("utf-8")
    payload["payload_sha256"] = hashlib.sha256(blob).hexdigest()
    return payload


def test_z3_formal_report_validator_rejects_semantically_invalid_blocked_reports() -> None:
    """A blocked report does not hold, gives its reason and has no proof sections."""
    payload = build_blocked_z3_formal_report_payload("z3-solver unavailable")

    holds_payload = _refresh_z3_payload_digest({**payload, "holds": True})
    with pytest.raises(ValueError, match="must not hold"):
        validate_z3_formal_report_payload(holds_payload)

    missing_reason = dict(payload)
    missing_reason.pop("reason")
    _refresh_z3_payload_digest(missing_reason)
    with pytest.raises(ValueError, match="include a reason"):
        validate_z3_formal_report_payload(missing_reason)

    section_payload = _refresh_z3_payload_digest({**payload, "safety": {"holds": False}})
    with pytest.raises(ValueError, match="must not carry proof sections"):
        validate_z3_formal_report_payload(section_payload)


def test_z3_formal_report_validator_rejects_semantically_invalid_pass_fail_reports() -> None:
    """The verdict of a report follows from its sections."""
    valid = build_z3_formal_report_payload(
        Z3FormalVerificationReport(
            holds=True,
            backend="z3",
            max_depth=1,
            safety=Z3ModelCheckingReport(True, "z3", 1, "unsat", [], ["safety_ok"]),
            temporal=Z3ModelCheckingReport(True, "z3", 1, "unsat", [], ["temporal_ok"]),
        )
    )

    pass_without_hold = _refresh_z3_payload_digest({**valid, "holds": False})
    with pytest.raises(ValueError, match="passing"):
        validate_z3_formal_report_payload(pass_without_hold)

    fail_with_hold = _refresh_z3_payload_digest({**valid, "status": "fail", "holds": True})
    with pytest.raises(ValueError, match="failed"):
        validate_z3_formal_report_payload(fail_with_hold)

    depth_mismatch = dict(valid)
    depth_mismatch["safety"] = {**valid["safety"], "max_depth": 2}
    _refresh_z3_payload_digest(depth_mismatch)
    with pytest.raises(ValueError, match="depth"):
        validate_z3_formal_report_payload(depth_mismatch)

    bad_solver_status = dict(valid)
    bad_solver_status["temporal"] = {**valid["temporal"], "solver_status": "unchecked"}
    _refresh_z3_payload_digest(bad_solver_status)
    with pytest.raises(ValueError, match="solver_status"):
        validate_z3_formal_report_payload(bad_solver_status)

    checked_spec_mismatch = _refresh_z3_payload_digest({**valid, "checked_specs": ["marking_bounds"]})
    with pytest.raises(ValueError, match="checked_specs"):
        validate_z3_formal_report_payload(checked_spec_mismatch)


def test_blocked_z3_formal_report_is_schema_versioned_and_fail_closed() -> None:
    """A blocked report has a schema version and does not hold."""
    payload = build_blocked_z3_formal_report_payload("z3-solver unavailable")

    assert payload["schema_version"] == "scpn-control.z3-formal-report.v2"
    assert payload["status"] == "blocked"
    assert payload["holds"] is False
    assert payload["safety"] is None
    assert payload["temporal"] is None
    assert validate_z3_formal_report_payload(payload) == payload


@requires_z3
def test_z3_combined_report_records_failed_safety_before_temporal_success() -> None:
    """A failed safety section decides, also beside a temporal section that holds."""
    report = verify_z3_formal_contracts(
        _transfer_net(),
        max_depth=2,
        marking_bounds={"sink": (0.0, 0.5)},
        temporal_specs=[EventuallyFires("move_eventually_fires", "move")],
    )
    payload = build_z3_formal_report_payload(report)

    assert report.holds is False
    assert payload["status"] == "fail"
    assert payload["safety"]["holds"] is False
    assert payload["temporal"]["holds"] is True
    assert "marking_bounds" in payload["checked_specs"]
    assert "move_eventually_fires" in payload["checked_specs"]


def test_z3_report_validator_rejects_blocked_payload_semantic_tampering() -> None:
    """A blocked report that was changed and sealed again is refused."""
    payload = build_blocked_z3_formal_report_payload("z3 unavailable in deployment image")

    blocked_with_sections = dict(payload)
    blocked_with_sections["safety"] = {"holds": False}
    _refresh_z3_payload_digest(blocked_with_sections)
    with pytest.raises(ValueError, match="must not carry proof sections"):
        validate_z3_formal_report_payload(blocked_with_sections)

    blocked_without_reason = dict(payload)
    blocked_without_reason["reason"] = ""
    _refresh_z3_payload_digest(blocked_without_reason)
    with pytest.raises(ValueError, match="include a reason"):
        validate_z3_formal_report_payload(blocked_without_reason)

    blocked_claiming_hold = dict(payload)
    blocked_claiming_hold["holds"] = True
    _refresh_z3_payload_digest(blocked_claiming_hold)
    with pytest.raises(ValueError, match="must not hold"):
        validate_z3_formal_report_payload(blocked_claiming_hold)


def test_z3_report_validator_rejects_report_level_type_tampering() -> None:
    """A value of the wrong type is refused in each field at the top."""
    valid = build_z3_formal_report_payload(
        Z3FormalVerificationReport(
            holds=True,
            backend="z3",
            max_depth=1,
            safety=Z3ModelCheckingReport(True, "z3", 1, "unsat", [], ["safety_ok"]),
            temporal=Z3ModelCheckingReport(True, "z3", 1, "unsat", [], ["temporal_ok"]),
        )
    )

    for key, value, match in (
        ("backend", "not-z3", "backend"),
        ("status", "unchecked", "status"),
        ("solver", "", "solver"),
        ("holds", "true", "holds"),
        ("max_depth", True, "max_depth"),
        ("checked_specs", [], "checked_specs"),
        ("scope", "unbounded claim", "scope"),
        ("claim_boundary", "certified", "claim_boundary"),
    ):
        tampered = dict(valid)
        tampered[key] = value
        _refresh_z3_payload_digest(tampered)
        with pytest.raises(ValueError, match=match):
            validate_z3_formal_report_payload(tampered)
