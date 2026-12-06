# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — CLI version fallback test
"""The CLI reports a development version when the distribution metadata is absent."""

from __future__ import annotations

import importlib
import importlib.metadata

import pytest

import scpn_control.cli as cli


def _installed_or_dev() -> str:
    """Return what the CLI should report in this environment (CI runs from ``src`` without installing)."""
    try:
        return importlib.metadata.version("scpn-control")
    except importlib.metadata.PackageNotFoundError:
        return "0.0.0.dev"


def test_cli_version_falls_back_when_the_distribution_is_not_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A run from a source tree without the installed distribution reports ``0.0.0.dev``.

    The module resolves its version at import time, so the test reloads it with the
    metadata lookup raising ``PackageNotFoundError`` and reloads it again afterwards.
    """

    def _not_installed(name: str) -> str:
        """Stand in for the metadata lookup of a distribution that is not installed."""
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", _not_installed)
    try:
        assert importlib.reload(cli)._VERSION == "0.0.0.dev"
    finally:
        monkeypatch.undo()
        importlib.reload(cli)
    assert cli._VERSION == _installed_or_dev()


def test_cli_version_reports_the_installed_distribution(monkeypatch: pytest.MonkeyPatch) -> None:
    """An installed distribution's version is what the CLI reports."""

    def _installed(name: str) -> str:
        """Stand in for the metadata lookup of an installed 9.9.9 distribution."""
        assert name == "scpn-control"
        return "9.9.9"

    monkeypatch.setattr(importlib.metadata, "version", _installed)
    try:
        assert importlib.reload(cli)._VERSION == "9.9.9"
    finally:
        monkeypatch.undo()
        importlib.reload(cli)
    assert cli._VERSION == _installed_or_dev()
