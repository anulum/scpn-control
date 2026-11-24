# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Immutable benchmark run records
"""Create immutable benchmark records and digest-bound latest indexes."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence
from uuid import uuid4

from scpn_control.benchmark_artifacts import DIRECTORY_DIGEST_ALGORITHM
from scpn_control.benchmark_artifacts import path_size as _path_size
from scpn_control.benchmark_artifacts import sha256_path as _sha256_path
from scpn_control.benchmark_output_lease import BenchmarkOutputLease
from scpn_control.benchmark_record_integrity import (
    _IDENTIFIER,
    _json_bytes,
    _sha256_bytes,
)
from scpn_control.benchmark_record_integrity import (
    LATEST_SCHEMA as LATEST_SCHEMA,
)
from scpn_control.benchmark_record_integrity import (
    RUN_SCHEMA as RUN_SCHEMA,
)
from scpn_control.benchmark_record_integrity import (
    load_verified_latest as load_verified_latest,
)
from scpn_control.benchmark_source_provenance import (
    SourceSnapshot,
    capture_source_snapshot,
    runtime_identity,
)

CAMPAIGN_ENV = "SCPN_BENCHMARK_CAMPAIGN_ID"

_SECRET_OPTION = re.compile(r"(?i)(token|secret|password|credential|api[-_]?key)")


def _utc_now() -> str:
    """Return the current UTC time in ISO 8601 with microseconds and a ``Z`` suffix."""
    return datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _validate_identifier(value: str, label: str) -> str:
    """Return ``value`` when it is a safe record identifier, else raise ``ValueError`` naming ``label``."""
    if _IDENTIFIER.fullmatch(value) is None:
        raise ValueError(f"{label} must match {_IDENTIFIER.pattern}")
    return value


def new_campaign_id() -> str:
    """Return a collision-resistant UTC benchmark campaign identifier."""
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    return f"{timestamp}-{uuid4().hex[:12]}"


def redact_command(command: Sequence[str]) -> list[str]:
    """Return command arguments with credential-like values redacted."""
    redacted: list[str] = []
    hide_next = False
    for argument in command:
        if hide_next:
            redacted.append("[REDACTED_SECRET]")
            hide_next = False
            continue
        if argument.startswith("--") and "=" in argument:
            option, value = argument.split("=", 1)
            redacted.append(f"{option}=[REDACTED_SECRET]" if _SECRET_OPTION.search(option) else argument)
            continue
        redacted.append(argument)
        if argument.startswith("-") and _SECRET_OPTION.search(argument):
            hide_next = True
    return redacted


def portable_argument(argument: str, repository_root: Path) -> str:
    """Return a recorded argument without the checkout's location on this host.

    Parameters
    ----------
    argument : str
        One command-line argument or recorded path. For ``--option=value`` only
        the value is converted.
    repository_root : pathlib.Path
        Checkout root the evidence belongs to.

    Returns
    -------
    str
        The repository-relative POSIX path when the argument (or its value) is
        an absolute path that resolves inside ``repository_root``; otherwise the
        argument unchanged.

    Notes
    -----
    Relative arguments stay as the caller gave them, and absolute paths
    outside the checkout keep the caller's spelling. Symbolic links are resolved
    on both sides before the comparison; a link loop raises as in
    ``Path.resolve``. Nothing is read or created.
    """
    option, separator, value = argument.partition("=") if argument.startswith("--") else ("", "", argument)
    candidate = Path(value)
    if not candidate.is_absolute():
        return argument
    try:
        relative = candidate.resolve().relative_to(repository_root.resolve())
    except ValueError:
        return argument
    return f"{option}{separator}{relative.as_posix()}"


def require_recorded_campaign(*outputs: Path, repository_root: Path) -> str | None:
    """Require wrapper custody before a producer writes persistent evidence.

    Paths outside the repository benchmark evidence roots are treated as
    temporary scratch and do not require a campaign. Persistent destinations
    under ``validation/reports`` or ``artifacts`` fail closed unless
    :data:`CAMPAIGN_ENV` is present.

    Returns
    -------
    str | None
        The shared campaign identifier, or ``None`` for temporary outputs.

    Raises
    ------
    RuntimeError
        If a persistent destination is used outside the recorded runner.
    ValueError
        If a supplied campaign identifier is malformed.
    """
    root = repository_root.resolve()
    persistent_roots = (
        (root / "validation" / "reports").resolve(),
        (root / "artifacts").resolve(),
        (root / "benchmarks").resolve(),
        (root / "gpu_results").resolve(),
    )
    persistent = any(
        output.resolve().is_relative_to(persistent_root) for output in outputs for persistent_root in persistent_roots
    )
    if not persistent:
        return None
    campaign_id = os.environ.get(CAMPAIGN_ENV)
    if campaign_id is None:
        raise RuntimeError(
            f"persistent benchmark output requires tools/run_recorded_benchmark.py; {CAMPAIGN_ENV} is not set"
        )
    return _validate_identifier(campaign_id, "campaign id")


def _git_commit(repository_root: Path) -> str:
    """Resolve HEAD without spawning a command or trusting shell state."""
    try:
        marker = repository_root / ".git"
        if marker.is_file():
            marker_text = marker.read_text(encoding="utf-8").strip()
            prefix = "gitdir: "
            if not marker_text.startswith(prefix):
                return "unknown"
            git_directory = (repository_root / marker_text.removeprefix(prefix)).resolve()
        else:
            git_directory = marker
        head = (git_directory / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref: "):
            return head.lower() if re.fullmatch(r"[0-9a-fA-F]{40,64}", head) else "unknown"
        reference = head.removeprefix("ref: ")
        common_directory = git_directory
        common_marker = git_directory / "commondir"
        if common_marker.is_file():
            common_directory = (git_directory / common_marker.read_text(encoding="utf-8").strip()).resolve()
        loose_reference = common_directory / reference
        if loose_reference.is_file():
            candidate = loose_reference.read_text(encoding="utf-8").strip()
            return candidate.lower() if re.fullmatch(r"[0-9a-fA-F]{40,64}", candidate) else "unknown"
        packed_references = common_directory / "packed-refs"
        if packed_references.is_file():
            suffix = f" {reference}"
            for line in packed_references.read_text(encoding="utf-8").splitlines():
                if line.endswith(suffix):
                    candidate = line.split(" ", 1)[0]
                    return candidate.lower() if re.fullmatch(r"[0-9a-fA-F]{40,64}", candidate) else "unknown"
    except OSError:
        return "unknown"
    return "unknown"


def _dependency_lock_digest(repository_root: Path) -> tuple[str, list[str]]:
    """Return the SHA-256 over the present dependency locks and the relative paths it covers."""
    candidates = (
        Path("uv.lock"),
        Path("requirements/ci-test.txt"),
        Path("scpn-control-rs/Cargo.lock"),
    )
    digest = hashlib.sha256()
    included: list[str] = []
    for relative_path in candidates:
        path = repository_root / relative_path
        if not path.is_file():
            continue
        included.append(relative_path.as_posix())
        digest.update(relative_path.as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest(), included


def _cpu_model() -> str:
    """Return the first ``model name`` of ``/proc/cpuinfo``, else ``platform.processor()``, else ``unknown``."""
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _host_context() -> dict[str, Any]:
    """Return the host facts recorded at start and end: CPU, affinity, load, platform, Python, isolation labels."""
    affinity_getter: Callable[[int], set[int]] | None = getattr(os, "sched_getaffinity", None)
    load_getter: Callable[[], tuple[float, float, float]] | None = getattr(os, "getloadavg", None)
    affinity = sorted(affinity_getter(0)) if affinity_getter is not None else None
    try:
        load_average = list(load_getter()) if load_getter is not None else None
    except OSError:
        load_average = None
    return {
        "cpu_model": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "cpu_affinity": affinity,
        "load_average": load_average,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "isolation": os.environ.get("SCPN_BENCHMARK_ISOLATION", "unspecified"),
        "concurrent_heavy_jobs": os.environ.get("SCPN_BENCHMARK_CONCURRENT_HEAVY_JOBS", "unspecified"),
    }


def _display_path(path: Path, repository_root: Path) -> str:
    """Return ``path`` relative to the repository as POSIX text, or its absolute form outside it."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(repository_root.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def _write_exclusive(path: Path, data: bytes) -> None:
    """Create ``path`` with ``data``, refusing to overwrite an existing file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(data)


def _copy_file_exclusive(source: Path, destination: Path) -> None:
    """Copy ``source`` into a newly created ``destination``, refusing an existing one."""
    with destination.open("xb") as target, source.open("rb") as source_handle:
        shutil.copyfileobj(source_handle, target)


def _atomic_replace(path: Path, data: bytes) -> None:
    """Replace ``path`` with ``data`` through an exclusive temporary file and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        _write_exclusive(temporary, data)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class BenchmarkOutput:
    """Describe one output produced by a recorded benchmark command.

    Parameters
    ----------
    role:
        Stable descriptive role such as ``report`` or ``markdown``.
    path:
        Producer destination. Existing bytes are retained before execution.
    """

    role: str
    path: Path

    def __post_init__(self) -> None:
        """Refuse an output role that is not a safe record identifier."""
        _validate_identifier(self.role, "output role")


@dataclass
class BenchmarkRun:
    """Own one immutable benchmark campaign from reservation to finalisation.

    Instances are created with :meth:`begin`. A run directory is reserved
    before the producer executes, and :meth:`finish` records every resulting
    artifact plus success or failure. Only successful runs advance ``latest``.
    """

    repository_root: Path
    records_root: Path
    family: str
    campaign_id: str
    run_directory: Path
    outputs: tuple[BenchmarkOutput, ...]
    command: tuple[str, ...]
    started_utc: str
    source_commit: str
    dependency_lock_sha256: str
    dependency_locks: tuple[str, ...]
    host_start: Mapping[str, Any]
    evidence_class: str
    measurement: Mapping[str, Any]
    legacy: tuple[Mapping[str, Any], ...]
    output_lease: BenchmarkOutputLease
    displaced_outputs: tuple[tuple[Path, Path], ...]
    source_start: SourceSnapshot
    runtime_start: Mapping[str, Any]

    @classmethod
    def begin(
        cls,
        *,
        repository_root: Path,
        records_root: Path,
        family: str,
        outputs: Sequence[BenchmarkOutput],
        command: Sequence[str],
        campaign_id: str | None = None,
        evidence_class: str = "local_regression",
        measurement: Mapping[str, Any] | None = None,
    ) -> BenchmarkRun:
        """Reserve destinations and displace old outputs after verified archival.

        Producers must recreate every declared file or directory. Existing bytes
        remain in the legacy archive and the run's ``prior-output`` directory.
        Archives are keyed by digest algorithm and digest, with a fixed basename;
        reuse verifies kind and content. Prior/failed custody uses declaration
        indices, so case-distinct role labels remain distinct on Windows.
        Failed runs quarantine recreated outputs and restore every predecessor.
        Overlapping
        recorded campaigns refuse before any destination is changed. Relative
        destinations are resolved against the current directory once at begin;
        later working-directory changes cannot redirect custody or recovery.

        Parameters
        ----------
        repository_root, records_root : Path
            Repository identity/lease root and immutable campaign storage. Paths
            resolve against cwd; custody must not overlap any output namespace.
        family : str
            Descriptive identifier, shared by its latest-completed index.
        outputs : sequence of BenchmarkOutput
            Distinct regular-file or directory destinations. Existing data is
            preserved; symlinks and special entries refuse before displacement.
        command : sequence of str
            Recorded argument vector. This API does not execute it.
        campaign_id : str or None
            Unique invocation identifier; environment or generated default when
            absent. A lease refusal does not consume an unstarted identifier.
        evidence_class : str
            Caller-supplied evidence label; it grants no measurement authority.
        measurement : mapping or None
            Caller-supplied metadata, copied into the record without inference.

        Returns
        -------
        BenchmarkRun
            Reserved invocation with displaced originals and observed host context.

        Raises
        ------
        FileExistsError
            If the requested campaign identifier already exists.
        ValueError
            Invalid identifiers, output roles/types or overlapping custody.
        RuntimeError, OSError
            Reservation, verified archival or recovery fails. An incomplete
            recovery retains its lease and bytes for explicit inspection.
        """
        root = repository_root.resolve()
        custody = records_root.resolve()
        run_family = _validate_identifier(family, "benchmark family")
        run_id = _validate_identifier(campaign_id or os.environ.get(CAMPAIGN_ENV) or new_campaign_id(), "campaign id")
        normalised_outputs = tuple(outputs)
        roles = [output.role for output in normalised_outputs]
        if len(set(roles)) != len(roles):
            raise ValueError("benchmark output roles must be unique")

        if any(output.path.is_symlink() for output in normalised_outputs):
            raise ValueError("benchmark outputs cannot be symlinks")

        normalised_outputs = tuple(BenchmarkOutput(output.role, output.path.resolve()) for output in normalised_outputs)
        run_directory = custody / "runs" / run_family / run_id
        if run_directory.exists():
            raise FileExistsError(f"benchmark campaign already exists: {run_directory}")
        if any(
            custody.is_relative_to(output.path.resolve()) or output.path.resolve().is_relative_to(custody)
            for output in normalised_outputs
        ):
            raise ValueError("benchmark outputs must not overlap the records root")
        for output in normalised_outputs:
            if output.path.exists():
                _path_size(output.path)
        lease = BenchmarkOutputLease.acquire(root, [output.path for output in normalised_outputs], run_directory)
        displaced: list[tuple[Path, Path]] = []
        try:
            run_directory.mkdir(parents=True, exist_ok=False)
            _write_exclusive(
                run_directory / "invocation.json",
                _json_bytes(
                    {
                        "protocol": "reserved-empty-destination.v1",
                        "campaign_id": run_id,
                        "benchmark_family": run_family,
                        "reservation_id": lease.marker.stem,
                        "command": list(redact_command(command)),
                        "outputs": [
                            {
                                "role": output.role,
                                "path": str(output.path.resolve()),
                                "prior_output": str(run_directory / "prior-output" / str(ordinal)),
                            }
                            for ordinal, output in enumerate(normalised_outputs)
                        ],
                    }
                ),
            )
            legacy_entries: list[Mapping[str, Any]] = []
            for output in normalised_outputs:
                if not output.path.exists():
                    continue
                digest = _sha256_path(output.path)
                directory = output.path.is_dir()
                algorithm = DIRECTORY_DIGEST_ALGORITHM if directory else "sha256"
                legacy_path = custody / "legacy" / algorithm / digest / "artifact"
                if not legacy_path.exists():
                    legacy_path.parent.mkdir(parents=True, exist_ok=True)
                    if directory:
                        try:
                            shutil.copytree(output.path, legacy_path)
                        except FileExistsError:
                            pass
                    else:
                        try:
                            _copy_file_exclusive(output.path, legacy_path)
                        except FileExistsError:
                            pass
                if (
                    legacy_path.is_symlink()
                    or not (legacy_path.is_dir() if directory else legacy_path.is_file())
                    or _sha256_path(legacy_path) != digest
                ):
                    raise RuntimeError(f"legacy benchmark kind or digest mismatch at {legacy_path}")
                legacy_entries.append(
                    {
                        "role": output.role,
                        "source_path": _display_path(output.path, root),
                        "archived_path": _display_path(legacy_path, root),
                        "sha256": digest,
                        "digest_algorithm": algorithm,
                    }
                )

            lock_digest, lock_paths = _dependency_lock_digest(root)
            run = cls(
                repository_root=root,
                records_root=custody,
                family=run_family,
                campaign_id=run_id,
                run_directory=run_directory,
                outputs=normalised_outputs,
                command=tuple(redact_command(command)),
                started_utc=_utc_now(),
                source_commit=_git_commit(root),
                dependency_lock_sha256=lock_digest,
                dependency_locks=tuple(lock_paths),
                host_start=_host_context(),
                evidence_class=evidence_class,
                measurement=dict(measurement or {}),
                legacy=tuple(legacy_entries),
                output_lease=lease,
                displaced_outputs=(),
                source_start=capture_source_snapshot(root),
                runtime_start=runtime_identity(),
            )

            try:
                for ordinal, output in enumerate(normalised_outputs):
                    if output.path.exists():
                        destination = run_directory / "prior-output" / str(ordinal)
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        displaced.append((output.path, destination))
                        shutil.move(str(output.path), destination)
            except BaseException:
                while displaced:
                    original, saved = displaced[-1]
                    if not saved.exists():
                        if not original.exists():
                            raise RuntimeError(f"benchmark recovery cannot locate original output: {original}")
                        displaced.pop()
                        continue
                    if original.exists() or original.is_symlink():
                        if not original.is_symlink() and _sha256_path(original) == _sha256_path(saved):
                            retained = run_directory / "failed-displacement" / f"{saved.name}-{uuid4().hex}"
                            retained.parent.mkdir(parents=True, exist_ok=True)
                            shutil.move(str(saved), retained)
                            displaced.pop()
                            continue
                        raise RuntimeError(f"benchmark recovery destination is occupied: {original}")
                    shutil.move(str(saved), original)
                    displaced.pop()
                raise
            run.displaced_outputs = tuple(displaced)
            return run
        except BaseException:
            if not displaced:
                lease.release()
            raise

    def finish(self, *, exit_code: int) -> Path:
        """Seal output artifacts and return the immutable manifest path.

        A zero exit code with every reserved destination recreated is successful.
        Failed or incomplete runs remain preserved but cannot update the
        digest-bound latest index. Their recreated destinations are moved into
        ``failed-output`` after digest verification; all displaced originals
        are restored, so destinations cannot mix successful and failed cohorts.
        Recovery failures retain the reservation for explicit inspection.

        Immutable names use each output's zero-based declaration index, plus
        its file suffix (or ``.bin``); directory names use the index alone.
        Role labels remain in the manifest and cannot collide with file suffixes.
        Consumers resolve the explicit paths by role rather than guessing names;
        legacy role-named records remain readable.

        Parameters
        ----------
        exit_code : int
            Observed producer status. Only zero with every declared output
            recreated and containing data can advance latest.

        Returns
        -------
        Path
            Immutable JSON manifest, including failed runs and empty/missing roles.

        Raises
        ------
        FileExistsError
            The invocation was already sealed; records are never rewritten.
        ValueError, RuntimeError, OSError
            Artifact inspection, stable copying or recovery failed. The lease
            remains until an owner resolves the retained recovery state.
        """
        if type(exit_code) is not int:
            raise ValueError("benchmark exit code must be an integer, not a boolean or coerced value")
        manifest_path = self._seal(exit_code=exit_code)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        failed = manifest["status"] != "succeeded"
        if failed:
            sealed = {entry["role"]: entry["sha256"] for entry in manifest["artifacts"]}
            for ordinal, output in enumerate(self.outputs):
                if output.role not in sealed:
                    continue
                if _sha256_path(output.path) != sealed[output.role]:
                    raise RuntimeError("failed benchmark output changed before recovery")
                destination = self.run_directory / "failed-output" / str(ordinal)
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists() or destination.is_symlink():
                    raise RuntimeError(f"failed benchmark recovery destination is occupied: {destination}")
                shutil.move(str(output.path), destination)
        for original, saved in self.displaced_outputs:
            if failed and (original.exists() or original.is_symlink()):
                raise RuntimeError(f"benchmark recovery destination is occupied: {original}")
            if not original.exists():
                original.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(saved), original)
        self.output_lease.release()
        return manifest_path

    def _seal(self, *, exit_code: int) -> Path:
        """Snapshot fresh outputs while the invocation still owns its destinations."""
        manifest_path = self.run_directory / "manifest.json"
        if manifest_path.exists():
            raise FileExistsError(f"benchmark run is already finalised: {manifest_path}")

        artifact_entries: list[dict[str, Any]] = []
        missing_roles: list[str] = []
        empty_roles: list[str] = []
        for ordinal, output in enumerate(self.outputs):
            if output.path.is_symlink():
                raise ValueError("benchmark outputs cannot be symlinks")
            if not output.path.exists():
                missing_roles.append(output.role)
                continue
            source_digest = _sha256_path(output.path)
            suffix = (output.path.suffix or ".bin") if output.path.is_file() else ""
            immutable_path = self.run_directory / "artifacts" / f"{ordinal}{suffix}"
            if output.path.is_dir():
                shutil.copytree(output.path, immutable_path)
            else:
                _write_exclusive(immutable_path, output.path.read_bytes())
            if _sha256_path(immutable_path) != source_digest or _sha256_path(output.path) != source_digest:
                raise RuntimeError("benchmark output changed while being sealed")
            size = _path_size(immutable_path)
            if size == 0:
                empty_roles.append(output.role)
            artifact_entries.append(
                {
                    "role": output.role,
                    "kind": "directory" if output.path.is_dir() else "file",
                    "source_path": _display_path(output.path, self.repository_root),
                    "immutable_path": _display_path(immutable_path, self.repository_root),
                    "immutable_path_in_run": immutable_path.relative_to(self.run_directory).as_posix(),
                    "digest_algorithm": DIRECTORY_DIGEST_ALGORITHM if output.path.is_dir() else "sha256",
                    "size_bytes": size,
                    "sha256": _sha256_path(immutable_path),
                }
            )

        succeeded = exit_code == 0 and not missing_roles and not empty_roles
        # Drift policy: a source change between begin and seal taints the run. It is
        # sealed as evidence but never reported as succeeded or reproducible, and it
        # cannot advance latest, whatever the producer's exit code.
        source_end = capture_source_snapshot(self.repository_root)
        drift = source_end.tree_sha256 != self.source_start.tree_sha256
        status = "tainted" if drift else ("succeeded" if succeeded else "failed")
        manifest: dict[str, Any] = {
            "schema_version": RUN_SCHEMA,
            "campaign_id": self.campaign_id,
            "benchmark_family": self.family,
            "status": status,
            "reproducible": status == "succeeded" and self.source_start.worktree_vs_index == "clean",
            "source_provenance": {
                "start": self.source_start.to_record(),
                "end": source_end.to_record(),
                "drift": drift,
                "drift_policy": "taint",
            },
            "runtime": dict(self.runtime_start),
            "exit_code": exit_code,
            "started_utc": self.started_utc,
            "finished_utc": _utc_now(),
            "evidence_class": self.evidence_class,
            "production_claim_allowed": False,
            "source_commit": self.source_commit,
            "dependency_lock_sha256": self.dependency_lock_sha256,
            "dependency_locks": list(self.dependency_locks),
            "command": list(self.command),
            "measurement": dict(self.measurement),
            "host_start": dict(self.host_start),
            "host_end": _host_context(),
            "artifacts": artifact_entries,
            "missing_output_roles": missing_roles,
            "empty_output_roles": empty_roles,
            "legacy_inputs": list(self.legacy),
            "output_custody": {
                "protocol": "reserved-empty-destination.v1",
                "reservation_id": self.output_lease.marker.stem,
            },
        }
        unsigned = _json_bytes(manifest)
        manifest["payload_sha256"] = _sha256_bytes(unsigned)
        manifest_bytes = _json_bytes(manifest)
        _write_exclusive(manifest_path, manifest_bytes)

        if status == "succeeded":
            manifest_sha256 = _sha256_bytes(manifest_bytes)
            latest = {
                "schema_version": LATEST_SCHEMA,
                "benchmark_family": self.family,
                "campaign_id": self.campaign_id,
                "manifest_path": manifest_path.relative_to(self.records_root).as_posix(),
                "manifest_sha256": manifest_sha256,
                "artifact_sha256": {entry["role"]: entry["sha256"] for entry in artifact_entries},
                "updated_utc": _utc_now(),
            }
            _atomic_replace(self.records_root / "latest" / f"{self.family}.json", _json_bytes(latest))
        return manifest_path


__all__ = [
    "BenchmarkOutput",
    "BenchmarkRun",
    "CAMPAIGN_ENV",
    "LATEST_SCHEMA",
    "RUN_SCHEMA",
    "load_verified_latest",
    "new_campaign_id",
    "portable_argument",
    "redact_command",
    "require_recorded_campaign",
]
