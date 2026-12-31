# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Lean formal-verification report contracts.
"""Lean 4 formal-verification evidence contracts for SCPN controllers.

This module does not execute Lean. It defines the repository admission format
for machine-checked Lean artefacts produced by a reproducible Lean/Lake
toolchain. Safety-critical controller artefacts can reference these reports
through ``FormalVerificationEvidence``; the artifact loader then verifies that
the report and manifest agree byte-for-byte on the bounded proof claim.
"""

from __future__ import annotations

import hashlib
import json
import keyword
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from scpn_control._atomic import write_text_atomic

LEAN_FORMAL_REPORT_SCHEMA_VERSION = "scpn-control.lean4-formal-report.v1"
LEAN_FORMAL_REPORT_ALLOWED_FIELDS = frozenset(
    {
        "schema_version",
        "status",
        "backend",
        "solver",
        "lean_version",
        "checked_specs",
        "artifact_sha256",
        "proof_source_sha256",
        "lakefile_sha256",
        "theorem_names",
        "theorem_modules",
        "proved_contracts",
        "module_paths",
        "safety_case_ids",
        "claim_boundary",
        "proof_assumptions",
        "assumption_sha256",
        "payload_sha256",
    }
)
LEAN_REQUIRED_PROVED_CONTRACTS = frozenset({"pid.actuator_saturation", "snn.marking_bounds"})
LEAN_REQUIRED_CONTRACT_MODULE_PREFIXES = {
    "pid.actuator_saturation": "ScpnControl.PID",
    "snn.marking_bounds": "ScpnControl.SNN",
}
LEAN_REQUIRED_CONTRACT_MODULE_REFERENCES = {
    "pid.actuator_saturation": "scpn_control.control.pid_controller",
    "snn.marking_bounds": "scpn_control.scpn.controller",
}
LEAN_LEGACY_CONTRACT_SOURCE_PATHS = {
    "pid.actuator_saturation": "src/scpn_control/control/pid_controller.py",
    "snn.marking_bounds": "src/scpn_control/scpn/controller.py",
}
LEAN_REQUIRED_CONTRACT_SAFETY_CASE_IDS = {
    "pid.actuator_saturation": "SC-PID-ACTUATOR-SATURATION",
    "snn.marking_bounds": "SC-SNN-MARKING-BOUNDS",
}
_SAFETY_CASE_ID_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.:-")


class LeanFormalVerificationError(ValueError):
    """Raised when a Lean formal-verification report is not admissible."""


@dataclass(frozen=True)
class LeanFormalVerificationReport:
    """Machine-checkable Lean 4 report metadata for bounded controller claims."""

    status: str
    solver: str
    lean_version: str
    checked_specs: list[str]
    artifact_sha256: str
    proof_source_sha256: str
    lakefile_sha256: str
    theorem_names: list[str]
    theorem_modules: list[str]
    proved_contracts: list[str]
    module_paths: list[str]
    safety_case_ids: list[str]
    claim_boundary: str
    proof_assumptions: list[str]


def _is_sha256_hex(value: str) -> bool:
    """Return whether ``value`` is a 64-character hexadecimal SHA-256 digest."""
    if len(value) != 64:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


def _canonical_payload_sha256(payload: dict[str, Any]) -> str:
    """Return the SHA-256 of the canonical JSON payload without its own digest field."""
    payload_without_digest = dict(payload)
    payload_without_digest.pop("payload_sha256", None)
    encoded = json.dumps(
        payload_without_digest,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build a JSON object; refuse a repeated key."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise LeanFormalVerificationError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _load_json_object_no_duplicates(path: Path) -> dict[str, Any]:
    """Load a JSON object from ``path``, refusing duplicate keys and non-objects."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicate_json_keys)
    except (json.JSONDecodeError, UnicodeDecodeError, LeanFormalVerificationError) as exc:
        raise LeanFormalVerificationError(str(exc)) from exc
    if not isinstance(payload, dict):
        raise LeanFormalVerificationError("Lean 4 report must be a JSON object")
    return payload


def compute_assumption_sha256(proof_assumptions: list[str]) -> str:
    """Compute a canonical digest for bounded proof assumptions."""
    encoded = json.dumps(
        proof_assumptions,
        ensure_ascii=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _is_lean_identifier_segment(value: str, *, allow_prime: bool) -> bool:
    """Return True for one Lean identifier segment in linear time."""
    if not value:
        return False
    first = value[0]
    if not (first.isascii() and (first.isalpha() or first == "_")):
        return False
    for char in value[1:]:
        if char == "'" and allow_prime:
            continue
        if not (char.isascii() and (char.isalnum() or char == "_")):
            return False
    return True


def _is_dotted_lean_identifier(value: str, *, allow_prime: bool) -> bool:
    """Return True for dotted Lean names without regex backtracking risk."""
    segments = value.split(".")
    return all(_is_lean_identifier_segment(segment, allow_prime=allow_prime) for segment in segments)


def is_lean_theorem_name(value: str) -> bool:
    """Return True when ``value`` is an admissible dotted Lean theorem name."""
    return _is_dotted_lean_identifier(value, allow_prime=True)


def is_lean_module_name(value: str) -> bool:
    """Return True when ``value`` is an admissible dotted Lean module name."""
    return _is_dotted_lean_identifier(value, allow_prime=False)


def is_safety_case_id(value: str) -> bool:
    """Return True when ``value`` is an admissible safety-case identifier."""
    if not value:
        return False
    first = value[0]
    if first not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789":
        return False
    return all(char in _SAFETY_CASE_ID_CHARS for char in value)


def validate_non_empty_string_list(
    value: object,
    field_name: str,
    *,
    validator: Callable[[str], bool] | None = None,
) -> list[str]:
    """Validate a non-empty, duplicate-free string list."""
    if not isinstance(value, list) or not value:
        raise LeanFormalVerificationError(f"{field_name} must be a non-empty list")
    result: list[str] = []
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, str) or not item:
            raise LeanFormalVerificationError(f"{field_name} must contain non-empty strings")
        if validator is not None and not validator(item):
            raise LeanFormalVerificationError(f"{field_name} contains invalid identifier")
        if item in seen:
            raise LeanFormalVerificationError(f"{field_name} must not contain duplicates")
        seen.add(item)
        result.append(item)
    return result


def validate_safe_relative_path_list(value: object, field_name: str) -> list[str]:
    """Validate report path lists without accepting traversal or URI syntax."""
    paths = validate_non_empty_string_list(value, field_name)
    for path in paths:
        if not is_safe_relative_path(path):
            raise LeanFormalVerificationError(f"{field_name} must contain safe relative paths")
    return paths


def is_safe_relative_path(value: str) -> bool:
    """Return True when ``value`` is a safe repository-relative POSIX path."""
    if "\\" in value or "://" in value or value.startswith(("file:", "/", "~")):
        return False
    rel = PurePosixPath(value)
    return not rel.is_absolute() and not any(part in {"", ".", ".."} for part in rel.parts)


def is_python_module_name(value: str) -> bool:
    """Return True when ``value`` is a dotted importable Python module name."""
    segments = value.split(".")
    return all(segment.isidentifier() and not keyword.iskeyword(segment) for segment in segments)


def is_lean_module_reference(value: str) -> bool:
    """Return True for an importable module name or legacy safe source path."""
    return is_python_module_name(value) or is_safe_relative_path(value)


def validate_lean_module_reference_list(value: object, field_name: str) -> list[str]:
    """Validate production-module evidence links for installed and source trees."""
    module_references = validate_non_empty_string_list(value, field_name)
    for reference in module_references:
        if not is_lean_module_reference(reference):
            raise LeanFormalVerificationError(
                f"{field_name} must contain safe relative paths or importable module names"
            )
    return module_references


def validate_required_contract_theorem_coverage(
    *,
    proved_contracts: list[str],
    theorem_names: list[str],
    theorem_modules: list[str],
) -> None:
    """Validate that required contracts are covered by matching Lean theorem namespaces."""
    for contract, module_prefix in LEAN_REQUIRED_CONTRACT_MODULE_PREFIXES.items():
        if contract not in proved_contracts:
            continue
        if module_prefix not in theorem_modules:
            raise LeanFormalVerificationError(f"{contract} requires theorem_modules to include {module_prefix}")
        theorem_prefix = f"{module_prefix}."
        if not any(theorem.startswith(theorem_prefix) for theorem in theorem_names):
            raise LeanFormalVerificationError(f"{contract} requires theorem_names under {module_prefix}")


def validate_required_contract_evidence_links(
    *,
    proved_contracts: list[str],
    theorem_names: list[str],
    theorem_modules: list[str],
    module_paths: list[str],
    safety_case_ids: list[str],
) -> None:
    """Validate that Lean evidence links only to admitted production contracts."""
    expected_modules = {LEAN_REQUIRED_CONTRACT_MODULE_PREFIXES[contract] for contract in proved_contracts}
    unsupported_modules = sorted(set(theorem_modules).difference(expected_modules))
    if unsupported_modules:
        raise LeanFormalVerificationError(
            "Lean 4 report theorem_modules contains unsupported namespaces: " + ", ".join(unsupported_modules)
        )
    expected_prefixes = tuple(f"{module}." for module in sorted(expected_modules))
    unsupported_theorems = sorted(theorem for theorem in theorem_names if not theorem.startswith(expected_prefixes))
    if unsupported_theorems:
        raise LeanFormalVerificationError(
            "Lean 4 report theorem_names contains unsupported namespaces: " + ", ".join(unsupported_theorems)
        )
    expected_references_by_contract = {
        contract: {
            LEAN_REQUIRED_CONTRACT_MODULE_REFERENCES[contract],
            LEAN_LEGACY_CONTRACT_SOURCE_PATHS[contract],
        }
        for contract in proved_contracts
    }
    missing_references = sorted(
        LEAN_REQUIRED_CONTRACT_MODULE_REFERENCES[contract]
        for contract, accepted_references in expected_references_by_contract.items()
        if not accepted_references.intersection(module_paths)
    )
    if missing_references:
        raise LeanFormalVerificationError(
            "Lean 4 report module_paths missing required paths or importable module references: "
            + ", ".join(missing_references)
        )
    accepted_references = set().union(*expected_references_by_contract.values())
    unsupported_references = sorted(set(module_paths).difference(accepted_references))
    if unsupported_references:
        raise LeanFormalVerificationError(
            "Lean 4 report module_paths contains unsupported references: " + ", ".join(unsupported_references)
        )
    expected_case_ids = {LEAN_REQUIRED_CONTRACT_SAFETY_CASE_IDS[contract] for contract in proved_contracts}
    missing_case_ids = sorted(expected_case_ids.difference(safety_case_ids))
    if missing_case_ids:
        raise LeanFormalVerificationError(
            "Lean 4 report safety_case_ids missing required IDs: " + ", ".join(missing_case_ids)
        )
    unsupported_case_ids = sorted(set(safety_case_ids).difference(expected_case_ids))
    if unsupported_case_ids:
        raise LeanFormalVerificationError(
            "Lean 4 report safety_case_ids contains unsupported IDs: " + ", ".join(unsupported_case_ids)
        )


def validate_lean_solver_version_binding(*, solver: str, lean_version: str) -> None:
    """Validate that the report toolchain string is bound to Lean and its version."""
    if not solver.startswith("Lean "):
        raise LeanFormalVerificationError("Lean 4 report solver must identify Lean")
    if lean_version not in solver:
        raise LeanFormalVerificationError("Lean 4 report solver must include lean_version")


def validate_bounded_proof_assumptions(value: object) -> list[str]:
    """Validate explicit bounded proof assumptions for Lean evidence."""
    assumptions = validate_non_empty_string_list(value, "proof_assumptions")
    for assumption in assumptions:
        lowered = assumption.lower()
        if "bounded" not in lowered or "unbounded" in lowered:
            raise LeanFormalVerificationError("proof_assumptions must state bounded assumptions")
        if "certified" in lowered or "certification" in lowered:
            raise LeanFormalVerificationError("proof_assumptions must not claim certification")
    return assumptions


def build_lean_formal_report_payload(report: LeanFormalVerificationReport) -> dict[str, Any]:
    """Build a canonical Lean formal-verification report payload."""
    payload: dict[str, Any] = {
        "schema_version": LEAN_FORMAL_REPORT_SCHEMA_VERSION,
        "status": report.status,
        "backend": "lean4",
        "solver": report.solver,
        "lean_version": report.lean_version,
        "checked_specs": report.checked_specs,
        "artifact_sha256": report.artifact_sha256,
        "proof_source_sha256": report.proof_source_sha256,
        "lakefile_sha256": report.lakefile_sha256,
        "theorem_names": report.theorem_names,
        "theorem_modules": report.theorem_modules,
        "proved_contracts": report.proved_contracts,
        "module_paths": report.module_paths,
        "safety_case_ids": report.safety_case_ids,
        "claim_boundary": report.claim_boundary,
        "proof_assumptions": report.proof_assumptions,
        "assumption_sha256": compute_assumption_sha256(report.proof_assumptions),
    }
    validate_lean_formal_report_payload(payload, require_payload_sha256=False)
    payload["payload_sha256"] = _canonical_payload_sha256(payload)
    validate_lean_formal_report_payload(payload)
    return payload


def validate_lean_formal_report_payload(payload: object, *, require_payload_sha256: bool = True) -> None:
    """Validate a Lean formal-verification report payload."""
    if not isinstance(payload, dict):
        raise LeanFormalVerificationError("Lean 4 report must be an object")
    unsupported_fields = sorted(set(payload).difference(LEAN_FORMAL_REPORT_ALLOWED_FIELDS))
    if unsupported_fields:
        raise LeanFormalVerificationError("Lean 4 report contains unsupported fields: " + ", ".join(unsupported_fields))
    if payload.get("schema_version") != LEAN_FORMAL_REPORT_SCHEMA_VERSION:
        raise LeanFormalVerificationError("Lean 4 report schema_version is invalid")
    if payload.get("backend") != "lean4":
        raise LeanFormalVerificationError("Lean 4 report backend must be lean4")
    status = payload.get("status")
    if status not in {"pass", "fail", "blocked"}:
        raise LeanFormalVerificationError("Lean 4 report status is invalid")
    for field in ("solver", "lean_version", "claim_boundary"):
        value = payload.get(field)
        if not isinstance(value, str) or not value:
            raise LeanFormalVerificationError(f"Lean 4 report {field} is invalid")
    validate_lean_solver_version_binding(
        solver=str(payload["solver"]),
        lean_version=str(payload["lean_version"]),
    )
    boundary = str(payload["claim_boundary"]).lower()
    if "bounded" not in boundary or "unbounded" in boundary:
        raise LeanFormalVerificationError("Lean 4 report claim_boundary must state a bounded proof boundary")
    for field in ("artifact_sha256", "proof_source_sha256", "lakefile_sha256"):
        value = payload.get(field)
        if not isinstance(value, str) or not _is_sha256_hex(value):
            raise LeanFormalVerificationError(f"Lean 4 report {field} is invalid")
    proof_assumptions = validate_bounded_proof_assumptions(payload.get("proof_assumptions"))
    assumption_sha256 = payload.get("assumption_sha256")
    if not isinstance(assumption_sha256, str) or not _is_sha256_hex(assumption_sha256):
        raise LeanFormalVerificationError("Lean 4 report assumption_sha256 is invalid")
    if assumption_sha256.lower() != compute_assumption_sha256(proof_assumptions):
        raise LeanFormalVerificationError("Lean 4 report assumption_sha256 does not match proof_assumptions")
    checked_specs = validate_non_empty_string_list(payload.get("checked_specs"), "checked_specs")
    theorem_names = validate_non_empty_string_list(
        payload.get("theorem_names"),
        "theorem_names",
        validator=is_lean_theorem_name,
    )
    theorem_modules = validate_non_empty_string_list(
        payload.get("theorem_modules"),
        "theorem_modules",
        validator=is_lean_module_name,
    )
    proved_contracts = validate_non_empty_string_list(payload.get("proved_contracts"), "proved_contracts")
    unsupported_contracts = sorted(set(proved_contracts).difference(LEAN_REQUIRED_PROVED_CONTRACTS))
    if unsupported_contracts:
        raise LeanFormalVerificationError(
            "Lean 4 report proved_contracts contains unsupported contracts: " + ", ".join(unsupported_contracts)
        )
    module_paths = validate_lean_module_reference_list(payload.get("module_paths"), "module_paths")
    safety_case_ids = validate_non_empty_string_list(
        payload.get("safety_case_ids"),
        "safety_case_ids",
        validator=is_safety_case_id,
    )
    missing_contracts = sorted(LEAN_REQUIRED_PROVED_CONTRACTS.difference(proved_contracts))
    if missing_contracts:
        raise LeanFormalVerificationError(
            "Lean 4 report proved_contracts missing required contracts: " + ", ".join(missing_contracts)
        )
    missing_specs = sorted(set(proved_contracts).difference(checked_specs))
    if missing_specs:
        raise LeanFormalVerificationError(
            "Lean 4 report checked_specs missing proved contracts: " + ", ".join(missing_specs)
        )
    if len(theorem_modules) > len(theorem_names):
        raise LeanFormalVerificationError("Lean 4 report theorem_modules cannot exceed theorem_names")
    validate_required_contract_theorem_coverage(
        proved_contracts=proved_contracts,
        theorem_names=theorem_names,
        theorem_modules=theorem_modules,
    )
    validate_required_contract_evidence_links(
        proved_contracts=proved_contracts,
        theorem_names=theorem_names,
        theorem_modules=theorem_modules,
        module_paths=module_paths,
        safety_case_ids=safety_case_ids,
    )
    payload_digest = payload.get("payload_sha256")
    if payload_digest is None:
        if require_payload_sha256:
            raise LeanFormalVerificationError("Lean 4 report payload_sha256 is required")
    else:
        if not isinstance(payload_digest, str) or not _is_sha256_hex(payload_digest):
            raise LeanFormalVerificationError("Lean 4 report payload_sha256 is invalid")
        if payload_digest.lower() != _canonical_payload_sha256(payload):
            raise LeanFormalVerificationError("Lean 4 report payload_sha256 does not match payload")


def write_lean_formal_report(report: LeanFormalVerificationReport, path: str | Path) -> dict[str, Any]:
    """Write a canonical Lean formal-verification report and return the payload."""
    payload = build_lean_formal_report_payload(report)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(out, json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return payload


def load_lean_formal_report(path: str | Path) -> dict[str, Any]:
    """Load and validate a Lean formal-verification report payload."""
    payload = _load_json_object_no_duplicates(Path(path))
    validate_lean_formal_report_payload(payload)
    return payload
