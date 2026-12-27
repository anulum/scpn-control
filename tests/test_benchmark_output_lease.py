# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Benchmark output reservation tests
"""Exercise disjoint and conflicting output reservations across processes."""

from __future__ import annotations

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from child_coverage import CHILD_COVERAGE_PRELUDE, child_environment

from scpn_control.benchmark_output_lease import BenchmarkOutputLease


def test_disjoint_campaigns_coexist_and_released_paths_can_be_reused(tmp_path: Path) -> None:
    """Independent destinations remain concurrent while identical paths exclude."""
    first = BenchmarkOutputLease.acquire(tmp_path, [tmp_path / "one"], tmp_path / "run-one")
    second = BenchmarkOutputLease.acquire(tmp_path, [tmp_path / "two"], tmp_path / "run-two")
    with pytest.raises(RuntimeError, match="already reserved"):
        BenchmarkOutputLease.acquire(tmp_path, [tmp_path / "one/child"], tmp_path / "run-three")
    first.release()
    third = BenchmarkOutputLease.acquire(tmp_path, [tmp_path / "one/child"], tmp_path / "run-three")
    second.release()
    third.release()
    assert not list((tmp_path / "artifacts/benchmarks/output-leases").glob("*.json"))


def test_acquisition_waits_for_the_holder_of_an_empty_lock_file(tmp_path: Path) -> None:
    """The first campaign holds the lock before its file has a byte."""
    lock = tmp_path / "artifacts/benchmarks/output-leases/registry.lock"
    lock.parent.mkdir(parents=True)
    script = """
import sys
with open(sys.argv[1], "a+b") as handle:
    if sys.platform == "win32":
        import msvcrt
        msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
    else:
        import fcntl
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
    print("held", flush=True)
    sys.stdin.readline()
"""
    with (
        ThreadPoolExecutor(1) as pool,
        subprocess.Popen(
            [sys.executable, "-c", script, str(lock)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        ) as holder,
    ):
        assert holder.stdin is not None and holder.stdout is not None
        assert holder.stdout.readline() == "held\n"
        waiting = pool.submit(BenchmarkOutputLease.acquire, tmp_path, [tmp_path / "report"], tmp_path / "run")
        with pytest.raises(TimeoutError):
            waiting.result(timeout=1)
        holder.stdin.write("release\n")
        holder.stdin.flush()
        lease = waiting.result(timeout=30)
    assert lease.marker.is_file()
    lease.release()


@pytest.mark.parametrize("paths", [[], ["same", "same"], ["parent", "parent/child"], ["artifacts"]])
def test_invalid_output_namespaces_are_refused(tmp_path: Path, paths: list[str]) -> None:
    """Reject empty, overlapping and registry-containing output namespaces."""
    with pytest.raises(ValueError):
        BenchmarkOutputLease.acquire(tmp_path, [tmp_path / name for name in paths], tmp_path / "run")


def test_other_process_cannot_claim_parent_of_reserved_output(tmp_path: Path) -> None:
    """A real child process observes the same reservation registry."""
    lease = BenchmarkOutputLease.acquire(tmp_path, [tmp_path / "reports/item.json"], tmp_path / "run")
    script = """
import sys
from pathlib import Path
from scpn_control.benchmark_output_lease import BenchmarkOutputLease
root = Path(sys.argv[1])
try:
    BenchmarkOutputLease.acquire(root, [root / "reports"], root / "other-records/run")
except RuntimeError as error:
    assert "already reserved" in str(error)
else:
    raise AssertionError("cross-process overlapping output accepted")
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).parents[1] / "src"))
    try:
        result = subprocess.run(
            [sys.executable, "-c", script, str(tmp_path)], env=env, capture_output=True, text=True, timeout=600
        )
        assert result.returncode == 0, result.stderr
    finally:
        lease.release()


@pytest.mark.parametrize(
    "record", ['{"outputs":null}', '{"outputs":[]}', '{"outputs":["relative"]}', "[]", "", "{", "\ufffd"]
)
def test_unrecognised_reservation_metadata_fails_closed(tmp_path: Path, record: str) -> None:
    """Malformed reservation metadata cannot silently release another owner."""
    root = tmp_path / "artifacts/benchmarks/output-leases"
    root.mkdir(parents=True)
    (root / "interrupted.json").write_text(record)
    with pytest.raises(RuntimeError, match="invalid benchmark reservation"):
        BenchmarkOutputLease.acquire(tmp_path, [tmp_path / "report"], tmp_path / "run")


def test_invalid_utf8_reservation_is_retained_and_refused(tmp_path: Path) -> None:
    """Undecodable real marker bytes block unknown ownership without being removed."""
    root = tmp_path / "artifacts/benchmarks/output-leases"
    root.mkdir(parents=True)
    marker = root / "interrupted.json"
    marker.write_bytes(b"\xff")
    with pytest.raises(RuntimeError, match="invalid benchmark reservation"):
        BenchmarkOutputLease.acquire(tmp_path, [tmp_path / "report"], tmp_path / "run")
    assert marker.read_bytes() == b"\xff"


@pytest.mark.parametrize("event", ["tempfile.mkstemp", "os.link"])
def test_real_audit_denial_cannot_publish_partial_reservation(tmp_path: Path, event: str) -> None:
    """Actual allocation/publication refusals leave no marker and permit a later retry."""
    script = """
import json, sys
from pathlib import Path
from scpn_control.benchmark_output_lease import BenchmarkOutputLease
root = Path(sys.argv[1])
denied_event = sys.argv[2]
denial_pending = True
def deny_once(event: str, args: tuple[object, ...]) -> None:
    "Deny the selected actual Python audit operation once."
    global denial_pending
    if not denial_pending or event != denied_event:
        return
    path = Path(str(args[0 if event == "tempfile.mkstemp" else 1]))
    if path.parent == root / "artifacts/benchmarks/output-leases":
        denial_pending = False
        raise PermissionError("reservation operation denied by runtime audit policy")
sys.addaudithook(deny_once)
try:
    BenchmarkOutputLease.acquire(root, [root / "report"], root / "run")
except PermissionError as error:
    assert "audit policy" in str(error)
else:
    raise AssertionError("actual runtime denial was not enforced")
registry = root / "artifacts/benchmarks/output-leases"
assert not list(registry.glob("*.json"))
assert not list(registry.glob(".reservation-*.tmp"))
lease = BenchmarkOutputLease.acquire(root, [root / "report"], root / "retry")
assert json.loads(lease.marker.read_text(encoding="utf-8"))["outputs"] == [str(root / "report")]
lease.release()
"""
    result = subprocess.run(
        [sys.executable, "-c", CHILD_COVERAGE_PRELUDE + script, str(tmp_path), event],
        env=child_environment(source_root=Path(__file__).parents[1] / "src"),
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("occupied", [False, True])
def test_failed_displacement_recovery_retains_cross_process_reservation(tmp_path: Path, occupied: bool) -> None:
    """A real Python audit policy denial cannot reopen unrecovered outputs."""
    script = """
import sys
from pathlib import Path
from scpn_control.benchmark_records import BenchmarkOutput, BenchmarkRun
root = Path(sys.argv[1])
first, second = root / "first.json", root / "second.json"
occupied = sys.argv[2] == "True"
first.write_text("first original")
second.write_text("second original")
def deny_moves(event, args):
    "Apply a real runtime audit policy denying selected file moves."
    if event == "shutil.move":
        source = Path(args[0])
        if source == second:
            if occupied:
                first.write_text("new occupant")
            raise PermissionError("audit policy denies displacement")
        if source.parent.name == "prior-output":
            raise PermissionError("audit policy denies recovery")
sys.addaudithook(deny_moves)
try:
    BenchmarkRun.begin(repository_root=root, records_root=root / "records",
        family="recovery", outputs=[BenchmarkOutput("first", first), BenchmarkOutput("second", second)],
        command=["producer"], campaign_id="denied-recovery")
except (PermissionError, RuntimeError) as error:
    expected = "recovery destination is occupied" if occupied else "audit policy denies recovery"
    assert expected in str(error), str(error)
else:
    raise AssertionError("audit denial was not enforced")
assert first.read_text() == "new occupant" if occupied else not first.exists()
assert second.read_text() == "second original"
assert (root / "records/runs/recovery/denied-recovery/prior-output/0").read_text() == "first original"
"""
    env = child_environment(source_root=Path(__file__).parents[1] / "src")
    result = subprocess.run(
        [sys.executable, "-c", CHILD_COVERAGE_PRELUDE + script, str(tmp_path), str(occupied)],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr
    with pytest.raises(RuntimeError, match="already reserved"):
        BenchmarkOutputLease.acquire(tmp_path, [tmp_path / "first.json"], tmp_path / "new-run")
    assert not (tmp_path / "records/latest/recovery.json").exists()
