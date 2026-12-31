# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — pinned Node and pnpm of the hosted jobs tests
"""Every job takes pnpm from a lock with digests, and every place names the same releases."""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from tools.studio_source_checks import TOOL_VERSIONS

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ".github/requirements/pnpm"
ENABLE = [
    f"npm ci --prefix {FOLDER}",
    f'echo "$GITHUB_WORKSPACE/{FOLDER}/node_modules/.bin" >> "$GITHUB_PATH"',
]


def _json(name: str) -> dict[str, Any]:
    """Return a tracked JSON file as a mapping."""
    document: dict[str, Any] = json.loads((ROOT / name).read_text(encoding="utf-8"))
    return document


def _locked() -> dict[str, dict[str, Any]]:
    """Return the packages of the lock without the entry of the folder itself."""
    return {name: entry for name, entry in _json(f"{FOLDER}/package-lock.json")["packages"].items() if name}


def _node_jobs() -> dict[str, list[dict[str, Any]]]:
    """Return the steps of every hosted job that installs Node."""
    jobs: dict[str, list[dict[str, Any]]] = {}
    for path in sorted((ROOT / ".github/workflows").glob("*.yml")):
        for name, job in yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"].items():
            steps = job.get("steps", [])
            if any(step.get("uses", "").startswith("actions/setup-node@") for step in steps):
                jobs[f"{path.name}:{name}"] = steps
    return jobs


def test_every_package_of_the_lock_has_its_digest_and_comes_from_the_registry() -> None:
    """The programs for each system are packages of their own and are pinned as well."""
    packages = _locked()
    assert len(packages) > 1
    assert [name for name, entry in packages.items() if not entry["integrity"].startswith("sha512-")] == []
    assert [
        name for name, entry in packages.items() if not entry["resolved"].startswith("https://registry.npmjs.org/")
    ] == []


def test_the_web_client_names_the_release_and_the_digest_of_the_lock() -> None:
    """A raise that leaves one place behind would build with two releases."""
    pnpm = _locked()["node_modules/pnpm"]
    digest = base64.b64decode(pnpm["integrity"].removeprefix("sha512-")).hex()
    assert _json("studio-web/package.json")["packageManager"] == f"pnpm@{pnpm['version']}+sha512.{digest}"
    assert TOOL_VERSIONS["pnpm"] == pnpm["version"]


@pytest.mark.parametrize("job", sorted(_node_jobs()))
def test_a_job_takes_pnpm_from_the_lock_before_it_uses_it(job: str) -> None:
    """The step runs at the root of the repository, where the lock is."""
    steps = _node_jobs()[job]
    enabled = [index for index, step in enumerate(steps) if step.get("run", "").splitlines() == ENABLE]
    users = [index for index, step in enumerate(steps) if re.search(r"\bpnpm (?!and)", step.get("run", ""))]
    assert len(enabled) == 1
    assert steps[enabled[0]]["working-directory"] == "."
    assert users == [] or enabled[0] < users[0]


def test_the_guide_the_jobs_and_the_package_name_one_node_release() -> None:
    """A job on another release would test another program than the package asks for."""
    jobs = _node_jobs()
    assert len(jobs) == 5
    releases = {
        step["with"]["node-version"]
        for steps in jobs.values()
        for step in steps
        if "node-version" in step.get("with", {})
    }
    (release,) = releases
    guide = (ROOT / "docs/development.md").read_text(encoding="utf-8")
    assert set(re.findall(r"Node (\d+\.\d+\.\d+)", guide)) == {release}
    assert TOOL_VERSIONS["node"] == f"v{release}"
    assert _json("studio-web/package.json")["engines"]["node"].startswith(f">={release} ")
