#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — FAIR-MAST disruption binding-readiness extraction gate
"""Inspect verified FAIR-MAST artefacts before physical channel extraction.

This gate closes the SourceObjectManifest v2 transport boundary without
inventing physical bindings. It opens only provenance-verified derived NPZ
artefacts, reports exact group-aware source keys, and distinguishes transport
resolution from the unit, dimension, timebase, sign, and reduction decisions
owned by the later MAST signal-binding specification.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
# Run as a script, put the checkout on the import path; an import as
# ``validation.<module>`` leaves the caller's import path unchanged.
if __package__ in {None, ""} and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from validation.mast_disruption_signal_binding import assess_artifact_signal_bindings
from validation.mast_disruption_time_alignment import (
    MAST_TIME_ALIGNMENT_SCHEMA,
    TimeAlignmentError,
    align_verified_bound_channels,
)
from validation.mast_source_artifact_reader import (
    VerifiedSourceArtifact,
    load_verified_source_manifest,
    read_verified_npz_artifact,
)
from validation.mast_source_object_manifest import canonical_json_sha256
from validation.report_output_paths import checked_report_destination

BINDING_READINESS_SCHEMA = "scpn-control.mast-disruption-binding-readiness.v1"

TRANSPORT_RESOLVABLE_KEYS: dict[str, str] = {
    "time_s": "summary.time",
    "ip_amperes": "summary.ip",
    "ne_per_m3": "summary.line_average_n_e",
    "beta_normal": "equilibrium.beta_tor_normal",
    "q95_direct": "equilibrium.q95",
    "saddle_tesla": "magnetics.b_field_tor_probe_saddle_field",
}

PHYSICAL_BINDING_BLOCKERS: dict[str, tuple[str, tuple[str, ...]]] = {
    "axis_z_m": (
        "magnetic_axis_z_binding_unspecified",
        ("equilibrium.z", "equilibrium.x_point_z"),
    ),
    "bt_t_tesla": ("direct_bt_or_sourced_tf_current_absent", ()),
    "poloidal_probe_tesla": (
        "poloidal_probe_channel_reduction_unspecified",
        ("magnetics.b_field_pol_probe_cc_field",),
    ),
    "saddle_angles_rad": (
        "saddle_angle_units_and_probe_alignment_unspecified",
        (
            "magnetics.b_field_tor_probe_saddle_l_phi",
            "magnetics.b_field_tor_probe_saddle_m_phi",
            "magnetics.b_field_tor_probe_saddle_u_phi",
        ),
    ),
}


def assess_artifact_binding_readiness(artifact: VerifiedSourceArtifact) -> dict[str, Any]:
    """Return deterministic transport and physical-binding readiness for one shot.

    Parameters
    ----------
    artifact:
        Provenance-verified source artefact with exact group-aware archive keys.

    Returns
    -------
    dict[str, Any]
        Digest-bound report. ``channel_extraction_admissible`` remains false
        until the versioned physical signal-binding contract is available.
    """
    available = set(artifact.archive_keys)
    signal_binding_assessment = assess_artifact_signal_bindings(artifact)
    try:
        time_alignment_assessment = dict(align_verified_bound_channels(artifact).report)
    except TimeAlignmentError as exc:
        time_alignment_assessment = {
            "schema_version": MAST_TIME_ALIGNMENT_SCHEMA,
            "status": "alignment_blocked",
            "shot_id": artifact.shot_id,
            "artifact_sha256": artifact.artifact_sha256,
            "bound_scalar_alignment_complete": False,
            "full_canonical_extraction_admissible": False,
            "reason_code": "reference_or_source_timebase_inadmissible",
            "detail": str(exc),
            "payload_sha256": None,
        }
        time_alignment_assessment["payload_sha256"] = canonical_json_sha256(time_alignment_assessment)
    resolved: list[dict[str, str]] = []
    unresolved: list[dict[str, Any]] = []
    for semantic, archive_key in sorted(TRANSPORT_RESOLVABLE_KEYS.items()):
        if archive_key in available:
            resolved.append(
                {
                    "semantic": semantic,
                    "archive_key": archive_key,
                    "status": "transport_resolved",
                }
            )
        else:
            unresolved.append(
                {
                    "semantic": semantic,
                    "status": "source_key_absent",
                    "reason_code": "required_group_aware_source_key_absent",
                    "required_source_keys": [archive_key],
                    "available_source_keys": [],
                }
            )
    for semantic, (reason_code, candidates) in sorted(PHYSICAL_BINDING_BLOCKERS.items()):
        unresolved.append(
            {
                "semantic": semantic,
                "status": "physical_binding_unresolved",
                "reason_code": reason_code,
                "required_source_keys": list(candidates),
                "available_source_keys": sorted(available.intersection(candidates)),
            }
        )
    alignment_complete = bool(time_alignment_assessment["bound_scalar_alignment_complete"])
    blocking_contracts = [
        {
            "contract": "mast_signal_binding_spec",
            "reason_code": "binding_spec_contains_explicit_source_semantic_or_metadata_blockers",
        }
    ]
    resolved_contracts: list[dict[str, str]] = []
    if alignment_complete:
        resolved_contracts.append(
            {
                "contract": "cross_group_timebase_alignment",
                "status": "resolved_for_source_metadata_verified_scalar_bindings",
            }
        )
    else:
        blocking_contracts.insert(
            0,
            {
                "contract": "cross_group_timebase_alignment",
                "reason_code": "bound_scalar_time_alignment_not_complete",
            },
        )
    report: dict[str, Any] = {
        "schema_version": BINDING_READINESS_SCHEMA,
        "status": "blocked",
        "readiness_scope": "transport_only",
        "channel_extraction_admissible": False,
        "shot_id": artifact.shot_id,
        "artifact_kind": artifact.artifact_kind,
        "local_path": artifact.local_path,
        "source_uri": artifact.source_uri,
        "manifest_sha256": artifact.manifest_sha256,
        "artifact_sha256": artifact.artifact_sha256,
        "parent_digest": artifact.parent_digest,
        "transform_digest": artifact.transform_digest,
        "archive_keys": list(artifact.archive_keys),
        "resolved": resolved,
        "unresolved": unresolved,
        "signal_binding_assessment": signal_binding_assessment,
        "time_alignment_assessment": time_alignment_assessment,
        "resolved_contracts": resolved_contracts,
        "blocking_contracts": blocking_contracts,
        "payload_sha256": None,
    }
    report["payload_sha256"] = canonical_json_sha256(report)
    return report


def inspect_manifest_binding_readiness(
    manifest_path: Path,
    *,
    artifact_root: Path,
) -> dict[str, Any]:
    """Verify every acquired manifest artefact and build a readiness report.

    Parameters
    ----------
    manifest_path:
        SourceObjectManifest v2 JSON path.
    artifact_root:
        Root containing the manifest-declared derived NPZ files.

    Returns
    -------
    dict[str, Any]
        Deterministic campaign-level binding-readiness report.
    """
    manifest = load_verified_source_manifest(manifest_path, artifact_root=artifact_root)
    records: list[dict[str, Any]] = []
    for shot in sorted(manifest["shots"], key=lambda item: item["shot_id"]):
        shot_id = shot["shot_id"]
        if shot["status"] == "failed":
            records.append(
                {
                    "shot_id": shot_id,
                    "status": "not_acquired",
                    "reason": shot["error"],
                }
            )
            continue
        artifact = read_verified_npz_artifact(manifest, artifact_root=artifact_root, shot_id=shot_id)
        records.append(assess_artifact_binding_readiness(artifact))
    acquired = [record for record in records if record["status"] != "not_acquired"]
    report: dict[str, Any] = {
        "schema_version": BINDING_READINESS_SCHEMA,
        "status": "blocked",
        "readiness_scope": "transport_only",
        "channel_extraction_admissible": False,
        "manifest_sha256": manifest["payload_sha256"],
        "n_requested": len(records),
        "n_transport_verified": len(acquired),
        "n_not_acquired": len(records) - len(acquired),
        "shots": records,
        "payload_sha256": None,
    }
    report["payload_sha256"] = canonical_json_sha256(report)
    return report


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse the source-object manifest, artefact root and output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="SourceObjectManifest v2 JSON path.")
    parser.add_argument("--artifact-root", type=Path, required=True, help="Root holding declared NPZ artefacts.")
    parser.add_argument("--json-out", type=Path, required=True, help="Binding-readiness report output path.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Verify acquired artefacts and write the fail-closed readiness report.

    Before any input is read, the JSON destination is checked with
    ``checked_report_destination`` against the source-object manifest, the
    artefact root and this module's source. The artefacts the manifest declares
    under the root are not listed and so are not protected. Direct calls
    propagate the refusal, manifest and I/O errors; the module command maps
    value, I/O, type, key and runtime errors to a fixed stderr sentence and
    exit ``2`` without internal exception text.
    """
    args = _parse_args(argv)
    checked_report_destination(args.json_out, inputs=[args.manifest, args.artifact_root, Path(__file__)])
    report = inspect_manifest_binding_readiness(args.manifest, artifact_root=args.artifact_root)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        "binding readiness: "
        f"{report['n_transport_verified']} verified, {report['n_not_acquired']} unavailable "
        f"(status={report['status']})"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, TypeError, KeyError, RuntimeError):
        print("Could not write the MAST disruption binding-readiness report.", file=sys.stderr)
        raise SystemExit(2) from None
