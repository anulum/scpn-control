# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Admission guide identity tests

"""The admission guides print the identities that the code and its evidence hold.

A reader compares a package with the digests of a guide. One that lost two
characters while it was copied still looks like a digest and matches nothing. So
every digest and commit under ``docs/control`` is compared with its owner: a
constant of the admission module, the bytes of a fixture, or the producer record
inside a fixture.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from scpn_phase_orchestrator.reactor_semantics import (
    REACTOR_REGISTRY_V1_0_0,
    mif_merge_compression_handoff_from_mif_bytes,
    mif_merge_compression_handoff_to_bytes,
)

from scpn_control.reactor_semantic_admission import (
    SPO_CONTRACT_MODULE_SHA256,
    SPO_DISTRIBUTION,
    SPO_DISTRIBUTION_VERSION,
    SPO_RELEASE_WHEEL_SHA256,
    SPO_REVIEW_SCHEMA,
    SPO_REVIEW_SCHEMA_VERSION,
    TOKAMAK_CLOCK_CUSTODY_SHA256,
    TOKAMAK_CONFIGURATIONS,
    TOKAMAK_REVIEW_ID,
    TOKAMAK_REVIEW_SHA256,
    TOKAMAK_SOURCE_ARTIFACT_SHA256,
    TOKAMAK_SOURCE_ENVELOPE_SHA256,
    TOKAMAK_SOURCE_MANIFEST_SHA256,
    TOKAMAK_SOURCE_PLAN_SHA256,
    TOKAMAK_SOURCE_PROJECT,
    TOKAMAK_SOURCE_REVISION,
)

ROOT = Path(__file__).resolve().parents[1]
GUIDES = ROOT / "docs/control"
FIXTURES = ROOT / "tests/fixtures/reactor_semantic"

#: Source archive of SPO 1.3.1 as PyPI and the GitHub release list it. It is the
#: one printed digest that no constant and no fixture carries.
SPO_1_3_1_SOURCE_ARCHIVE_SHA256 = "c0318a85931eef3fba6615bb5ff587c749c5a83c766504d10cdf7f2ac94e6fe3"

# Shorter than a commit on purpose: a digest that was cut must be found as well.
_IDENTITY = re.compile(r"\b[0-9a-f]{20,}\b")


def _table(guide: str, header: str) -> dict[str, tuple[str, ...]]:
    """Return the rows under one table header, keyed by their first cell."""
    lines = (GUIDES / guide).read_text(encoding="utf-8").splitlines()
    rows: dict[str, tuple[str, ...]] = {}
    for line in lines[lines.index(header) + 2 :]:
        if not line.startswith("|"):
            break
        name, *cells = (cell.strip() for cell in line.strip("|").split("|"))
        rows[name] = tuple(cells)
    return rows


def _digest(payload: bytes) -> str:
    """Return the SHA-256 of a payload."""
    return hashlib.sha256(payload).hexdigest()


def _producer(assessment: bytes) -> tuple[str, str]:
    """Return the commit and the wheel digest that an assessment records."""
    payload = json.loads(assessment)["payload"]
    return payload["producer_revision"], payload["producer_artifact_sha256"]


def _handoff(source: bytes) -> bytes:
    """Return the bytes that the installed SPO makes of the MIF observation."""
    handoff = mif_merge_compression_handoff_from_mif_bytes(
        source,
        expected_sha256=_digest(source),
        registry=REACTOR_REGISTRY_V1_0_0,
    )
    return mif_merge_compression_handoff_to_bytes(handoff, registry=REACTOR_REGISTRY_V1_0_0)


def test_device_review_guide_prints_the_constants_of_the_binding() -> None:
    """Each row of the exact binding equals the constant that enforces it."""
    values = {
        "SPO distribution": f"{SPO_DISTRIBUTION}=={SPO_DISTRIBUTION_VERSION}",
        "Public wheel SHA-256": SPO_RELEASE_WHEEL_SHA256,
        "Decoder module SHA-256": SPO_CONTRACT_MODULE_SHA256,
        "Review schema": SPO_REVIEW_SCHEMA,
        "Review schema version": SPO_REVIEW_SCHEMA_VERSION,
        "Review envelope SHA-256": TOKAMAK_REVIEW_SHA256,
        "Review ID": TOKAMAK_REVIEW_ID,
        "Device producer": TOKAMAK_SOURCE_PROJECT,
        "Producer revision": TOKAMAK_SOURCE_REVISION,
        "Producer wheel SHA-256": TOKAMAK_SOURCE_ARTIFACT_SHA256,
        "Manifest SHA-256": TOKAMAK_SOURCE_MANIFEST_SHA256,
        "Source envelope SHA-256": TOKAMAK_SOURCE_ENVELOPE_SHA256,
        "Source plan SHA-256": TOKAMAK_SOURCE_PLAN_SHA256,
        "Configurations": "`, `".join(TOKAMAK_CONFIGURATIONS),
        "Clock-custody SHA-256": TOKAMAK_CLOCK_CUSTODY_SHA256,
    }
    printed = _table("device_diagnostic_review_admission.md", "| Object | Identity |")
    assert printed == {name: (f"`{value}`",) for name, value in values.items()}
    assert {len(value) for name, value in values.items() if name.endswith("SHA-256")} == {64}


def test_regime_guide_prints_the_size_and_digest_of_each_reference_artifact() -> None:
    """The table names the bytes of the fixtures and of the rebuilt handoff."""
    source = (FIXTURES / "mif_merge_compression_observation_v1.json").read_bytes()
    artifacts = {
        "MIF source envelope": source,
        "SPO semantic handoff": _handoff(source),
        "SPO regime assessment": (FIXTURES / "mif_regime_assessment_spo_1_3_1.json").read_bytes(),
    }
    printed = _table("reactor_regime_assessment_admission.md", "| Artifact | Bytes | SHA-256 |")
    assert printed == {name: (f"{len(payload):,}", f"`{_digest(payload)}`") for name, payload in artifacts.items()}


def test_every_identity_in_the_control_guides_has_a_known_owner() -> None:
    """No page prints a digest or a commit that nothing else holds."""
    source = (FIXTURES / "mif_merge_compression_observation_v1.json").read_bytes()
    historical = (FIXTURES / "mif_regime_assessment_spo_1_3_1.json").read_bytes()
    current = (FIXTURES / "mif_regime_assessment_spo_1_4_3.json").read_bytes()
    chain = {_digest(source), _digest(_handoff(source)), *_producer(historical)}
    owned = {
        "device_diagnostic_review_admission.md": {
            SPO_RELEASE_WHEEL_SHA256,
            SPO_CONTRACT_MODULE_SHA256,
            TOKAMAK_REVIEW_SHA256,
            TOKAMAK_REVIEW_ID,
            TOKAMAK_SOURCE_REVISION,
            TOKAMAK_SOURCE_ARTIFACT_SHA256,
            TOKAMAK_SOURCE_MANIFEST_SHA256,
            TOKAMAK_SOURCE_ENVELOPE_SHA256,
            TOKAMAK_SOURCE_PLAN_SHA256,
            TOKAMAK_CLOCK_CUSTODY_SHA256,
        },
        "reactor_regime_assessment_admission.md": {
            *chain,
            _digest(historical),
            _digest(current),
            *_producer(current),
        },
        "reactor_semantic_admission.md": {*chain, SPO_1_3_1_SOURCE_ARCHIVE_SHA256},
    }
    printed = {page.name: set(_IDENTITY.findall(page.read_text(encoding="utf-8"))) for page in GUIDES.glob("*.md")}
    assert {name: identities for name, identities in printed.items() if identities} == owned
    assert {len(identity) for identities in owned.values() for identity in identities} == {40, 64}
