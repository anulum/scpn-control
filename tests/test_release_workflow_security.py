# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Release workflow security regression tests.

"""Exercise production-publish guards and changelog extraction refusal."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _workflow(name: str) -> dict[str, Any]:
    """Load one committed workflow as its parsed mapping."""
    document = yaml.safe_load((ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8"))
    assert isinstance(document, dict), name
    return document


def test_production_pypi_step_requires_tag_for_push_and_dispatch() -> None:
    """Keep manually dispatched branch builds out of production PyPI."""
    workflow = _workflow("publish-pypi.yml")
    steps = workflow["jobs"]["publish"]["steps"]
    publish = next(step for step in steps if step.get("name") == "Publish to PyPI")
    condition = publish["if"]

    assert "startsWith(github.ref, 'refs/tags/v')" in condition
    assert "github.event_name == 'push'" in condition
    assert "github.event.inputs.repository == 'pypi'" in condition


def test_supply_chain_audit_uses_a_locked_version() -> None:
    """Reject a floating cargo-audit install in the security workflow."""
    workflow = _workflow("ci-security-supply-chain.yml")
    steps = workflow["jobs"]["rust-audit"]["steps"]
    install = next(step for step in steps if step.get("name") == "Install cargo-audit")
    assert install["run"] == "cargo install --locked cargo-audit --version 0.22.2"


def test_codeql_covers_all_supported_repository_languages() -> None:
    """Keep Python, TypeScript, and Rust analysis in the CodeQL matrix."""
    workflow = _workflow("codeql.yml")
    analyze = workflow["jobs"]["analyze"]
    assert set(analyze["strategy"]["matrix"]["language"]) == {
        "python",
        "javascript-typescript",
        "rust",
    }
    init = next(step for step in analyze["steps"] if step.get("uses", "").startswith("github/codeql-action/init@"))
    assert init["with"]["languages"] == "${{ matrix.language }}"
    assert init["with"]["build-mode"] == "none"


def test_precommit_remote_hooks_are_pinned_to_commit_objects() -> None:
    """Refuse moving tag references in the hook execution policy."""
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    for repo in config["repos"]:
        if repo["repo"] != "local":
            assert re.fullmatch(r"[0-9a-f]{40}", repo["rev"])


# The release job runs this step in POSIX bash on ubuntu-latest. On Windows,
# subprocess resolves "bash" from System32 before PATH; on the runner that WSL
# launcher has no distribution and exits 1, so the refusal cases would pass
# without running the step.
@pytest.mark.skipif(sys.platform == "win32", reason="release step runs in POSIX bash, not on win32")
@pytest.mark.parametrize(
    ("ref", "accepted"),
    [
        ("refs/tags/v0.23.0", True),
        ("refs/tags/v0.99.0", False),
        ("refs/tags/v0.23.00", False),
        ("refs/tags/v0.23.0/extra", False),
        ('refs/tags/v0.23.0") { system("id") }', False),
        ("refs/heads/main", False),
    ],
)
def test_release_changelog_extraction_refuses_unsafe_or_missing_tags(tmp_path: Path, ref: str, accepted: bool) -> None:
    """Run the actual release step with both valid and adversarial refs."""
    workflow = _workflow("release.yml")
    steps = workflow["jobs"]["release"]["steps"]
    script = next(step["run"] for step in steps if step.get("id") == "changelog")
    output = tmp_path / "github_output"
    environment = {**os.environ, "GITHUB_REF": ref, "GITHUB_OUTPUT": str(output), "RUNNER_TEMP": str(tmp_path)}

    result = subprocess.run(
        ["bash", "-e", "-c", script],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert (result.returncode == 0) is accepted, result.stderr
    if accepted:
        notes = (tmp_path / "release_notes.md").read_text(encoding="utf-8")
        assert "### Added" in notes
        assert "## [0.22.1]" not in notes
        assert len(notes) > 1000
        assert output.read_text(encoding="utf-8") == f"notes_file={tmp_path}/release_notes.md\n"
    else:
        assert not output.exists()


_DIGEST_IMAGE = re.compile(r"@sha256:[0-9a-f]{64}(?![0-9a-f])")
_PINNED_ACTION = re.compile(r"[^@\s]+@[0-9a-f]{40}")


def _all_workflows() -> list[tuple[str, dict[str, Any]]]:
    """Return every committed workflow file name with its parsed mapping."""
    loaded: list[tuple[str, dict[str, Any]]] = []
    for path in sorted((ROOT / ".github" / "workflows").glob("*.yml")):
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert isinstance(document, dict), path.name
        loaded.append((path.name, document))
    return loaded


def _jobs(workflow: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return the workflow's jobs, each as a mapping."""
    jobs = workflow.get("jobs", {})
    assert isinstance(jobs, dict)
    return {str(name): body for name, body in jobs.items() if isinstance(body, dict)}


def _container_images(job: dict[str, Any]) -> list[str]:
    """Return the job container and service images a job declares."""
    images: list[str] = []
    container = job.get("container")
    if isinstance(container, dict):
        images.append(str(container.get("image", "")))
    elif container is not None:
        images.append(str(container))
    services = job.get("services") or {}
    assert isinstance(services, dict)
    for service in services.values():
        images.append(str(service.get("image", "")) if isinstance(service, dict) else str(service))
    return images


def test_workflow_container_images_are_pinned_by_digest() -> None:
    """Every ``docker run`` command, job container and service image names a SHA-256 digest."""
    checked = 0
    for name, workflow in _all_workflows():
        for job in _jobs(workflow).values():
            for step in job.get("steps", []):
                script = step.get("run") if isinstance(step, dict) else None
                if not isinstance(script, str):
                    continue
                for command in script.replace("\\\n", " ").splitlines():
                    if "docker run" in command:
                        checked += 1
                        assert _DIGEST_IMAGE.search(command), f"{name}: {command.strip()}"
            for image in _container_images(job):
                checked += 1
                assert _DIGEST_IMAGE.search(image), f"{name}: {image}"
    assert checked >= 1


@pytest.mark.parametrize(("name", "attesting_job"), [("publish-pypi.yml", "build"), ("release.yml", "release")])
def test_release_attestation_is_pinned_and_job_scoped(name: str, attesting_job: str) -> None:
    """Only the attesting job may write attestations; every action is pinned by commit."""
    document = _workflow(name)
    assert document["permissions"] == {}
    jobs = _jobs(document)
    for job_name, job in jobs.items():
        for step in job.get("steps", []):
            if isinstance(step, dict) and "uses" in step:
                assert _PINNED_ACTION.fullmatch(str(step["uses"])), f"{name}: {step['uses']}"
        permissions = job.get("permissions", {})
        assert isinstance(permissions, dict)
        if job_name == attesting_job:
            assert permissions.get("id-token") == "write"
            assert permissions.get("attestations") == "write"
        else:
            assert "attestations" not in permissions
    attest = [
        step
        for step in jobs[attesting_job]["steps"]
        if str(step.get("uses", "")).startswith("actions/attest-build-provenance@")
    ]
    assert len(attest) == 1
    assert str(attest[0]["with"]["subject-path"]).strip()


def test_workflow_containers_mount_the_workspace_read_only() -> None:
    """A ``docker run`` that mounts the checked-out workspace mounts it read-only."""
    mounts: list[tuple[str, str]] = []
    for name, workflow in _all_workflows():
        for job in _jobs(workflow).values():
            for step in job.get("steps", []):
                script = step.get("run") if isinstance(step, dict) else None
                if not isinstance(script, str):
                    continue
                for command in script.replace("\\\n", " ").splitlines():
                    if "docker run" in command:
                        mounts.extend(
                            (name, mount) for mount in re.findall(r'-v\s+"?(\$GITHUB_WORKSPACE[^"\s]*)', command)
                        )
    assert mounts
    for name, mount in mounts:
        assert mount.endswith(":ro"), f"{name}: {mount}"
