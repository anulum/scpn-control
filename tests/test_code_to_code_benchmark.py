# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — code-to-code benchmark tests.

"""Unit coverage for the TORAX code-to-code benchmark adapter."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from validation import code_to_code_benchmark as c2c


class _FakeCoord:
    """Retain the historical authored coordinate fixture; no provider execution."""

    def __init__(self, values: NDArray[np.float64]) -> None:
        """Store the authored fixture values without simulation."""
        self.values = values


class _FakeSeries:
    """Retain the historical authored series fixture; no provider execution."""

    def __init__(self, values: NDArray[np.float64]) -> None:
        """Store the authored fixture values without simulation."""
        self.values = values

    def isel(self, *, time: int) -> _FakeSeries:
        """Select an authored time slice for the legacy extraction unit test."""
        return _FakeSeries(np.asarray(self.values[time]))


class _FakeDataset:
    """Retain the historical authored dataset fixture; no provider execution."""

    def __init__(
        self,
        values: dict[str, NDArray[np.float64]],
        *,
        rho: NDArray[np.float64] | None = None,
    ) -> None:
        """Store the authored fixture values without simulation."""
        self._values = values
        self.coords: dict[str, _FakeCoord] = {}
        if rho is not None:
            self.coords["rho_norm"] = _FakeCoord(rho)

    def __contains__(self, name: str) -> bool:
        """Report whether the authored dataset contains a scalar field."""
        return name in self._values

    def __getitem__(self, name: str) -> _FakeSeries:
        """Retrieve the authored fixture field by name."""
        return _FakeSeries(self._values[name])


class _FakeTreeNode:
    """Retain the historical authored node fixture; no provider execution."""

    def __init__(self, dataset: _FakeDataset) -> None:
        """Store the authored fixture values without simulation."""
        self.dataset = dataset


class _FakeDataTree:
    """Retain the historical authored tree fixture; no provider execution."""

    def __init__(self, profiles: _FakeDataset, scalars: _FakeDataset) -> None:
        """Store the authored fixture values without simulation."""
        self._nodes = {
            "profiles": _FakeTreeNode(profiles),
            "scalars": _FakeTreeNode(scalars),
        }

    def __getitem__(self, name: str) -> _FakeTreeNode:
        """Retrieve the authored fixture field by name."""
        return self._nodes[name.strip("/")]


def test_torax_config_maps_scenario_fields() -> None:
    """The TORAX 2.0 configuration carries the scenario fields under their 2.0 names."""
    cfg = c2c._torax_config_dict(c2c.ITER_SCENARIO)

    assert cfg["profile_conditions"]["I_p"] == c2c.ITER_SCENARIO["I_p"]
    assert cfg["profile_conditions"]["psi_source"] == "j"
    assert cfg["profile_conditions"]["n_e_bar"] == c2c.ITER_SCENARIO["n_e0"] * 0.8e19
    assert cfg["profile_conditions"]["normalize_n_e"] is False and cfg["profile_conditions"]["n_e_bar_is_f_GW"] is False
    assert cfg["plasma_composition"]["impurity"] == {"impurity_mode": "fractions", "species": "Ne"}
    assert cfg["numerics"]["current_diffusion_time_reduction_factor"] == 50.0
    assert cfg["geometry"]["model_name"] == "circular"
    assert cfg["transport"] == {"core_transport_models": {"constant": {"model_name": "prescribed"}}}
    assert cfg["time_step_calculator"] == {
        "calculator_type": "fixed",
        "dt": c2c.ITER_SCENARIO["dt"],
        "t_final": c2c.ITER_SCENARIO["t_final"],
    }
    assert cfg["geometry"]["R_major"] == c2c.ITER_SCENARIO["R0"]
    assert cfg["geometry"]["a_minor"] == c2c.ITER_SCENARIO["a"]
    assert cfg["geometry"]["B_0"] == c2c.ITER_SCENARIO["B0"]
    assert cfg["geometry"]["n_rho"] == c2c.ITER_SCENARIO["n_rho"]
    assert cfg["sources"]["generic_heat"]["P_total"] == c2c.ITER_SCENARIO["P_aux"] * 1.0e6


def test_repo_src_bootstrap_supports_direct_script_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    """Repo src bootstrap supports direct script execution."""
    repo_src = str(Path(c2c.__file__).resolve().parents[1] / "src")
    monkeypatch.setattr(sys, "path", [entry for entry in sys.path if entry != repo_src])

    c2c._ensure_repo_src_on_path()

    assert sys.path[0] == repo_src


def test_extract_torax_result_reads_profiles_and_scalars() -> None:
    """Extract torax result reads profiles and scalars."""
    rho = np.array([0.0, 0.5, 1.0])
    profiles = _FakeDataset(
        {
            "T_e": np.array([[1.0, 0.8, 0.2], [8.0, 5.0, 1.0]]),
            "T_i": np.array([[1.1, 0.9, 0.2], [7.0, 4.0, 0.8]]),
            "n_e": np.array([[1e20, 8e19, 3e19], [9e19, 7e19, 2e19]]),
        },
        rho=rho,
    )
    scalars = _FakeDataset(
        {
            "W_thermal_total": np.array([1.0e8, 2.5e8]),
            "tau_E": np.array([0.7, 1.2]),
        }
    )
    tree = _FakeDataTree(profiles, scalars)

    result = c2c._extract_torax_result(tree, c2c.ITER_SCENARIO, wall_time=0.25)

    assert result["status"] == "done"
    assert result["Te_avg"] == np.mean([8.0, 5.0, 1.0])
    assert result["Ti_avg"] == np.mean([7.0, 4.0, 0.8])
    assert result["tau_E_s"] == 1.2
    assert result["W_thermal_total_J"] == 2.5e8


def test_extract_torax_result_omits_absent_scalars() -> None:
    """Without stored energy and confinement time the result carries the profiles only."""
    profiles = _FakeDataset(
        {
            "T_e": np.array([[8.0, 5.0, 1.0]]),
            "T_i": np.array([[7.0, 4.0, 0.8]]),
            "n_e": np.array([[9e19, 7e19, 2e19]]),
        },
        rho=np.array([0.0, 0.5, 1.0]),
    )
    tree = _FakeDataTree(profiles, _FakeDataset({}))

    result = c2c._extract_torax_result(tree, c2c.ITER_SCENARIO, wall_time=0.5)

    assert "W_thermal_total_J" not in result and "tau_E_s" not in result
    assert result["Te_final"] == [8.0, 5.0, 1.0] and result["wall_time_s"] == 0.5


def test_compare_results_includes_ion_temperature_metrics() -> None:
    """Compare results includes ion temperature metrics."""
    scpn = {
        "rho": [0.0, 0.5, 1.0],
        "Te_final": [8.0, 5.0, 1.0],
        "Ti_final": [7.0, 4.0, 1.0],
    }
    torax = {
        "rho": [0.0, 1.0],
        "Te_final": [7.0, 1.0],
        "Ti_final": [6.0, 1.0],
        "tau_E_s": 1.1,
    }

    result = c2c._compare_results(scpn, torax)

    assert result["comparison"]["Te_rmse_keV"] > 0.0
    assert result["comparison"]["Ti_rmse_keV"] > 0.0
    assert result["comparison"]["torax_tau_E_s"] == 1.1


def test_compare_results_keeps_electron_metrics_when_torax_omits_ion_profile() -> None:
    """Compare results keeps electron metrics when torax omits ion profile."""
    scpn = {
        "rho": [0.0, 0.5, 1.0],
        "Te_final": [8.0, 5.0, 1.0],
        "Ti_final": [7.0, 4.0, 1.0],
    }
    torax = {
        "rho": [0.0, 1.0],
        "Te_final": [7.0, 1.0],
        "tau_E_s": 1.1,
    }

    result = c2c._compare_results(scpn, torax)

    assert result["comparison"]["Te_rmse_keV"] > 0.0
    assert "Ti_rmse_keV" not in result["comparison"]
    assert result["comparison"]["torax_tau_E_s"] == 1.1


def test_external_reference_report_blocks_when_torax_was_not_requested() -> None:
    """External reference report blocks when torax was not requested."""
    scpn = {
        "code": "scpn-control",
        "scenario": c2c.ITER_SCENARIO["name"],
        "rho": [0.0, 1.0],
        "Te_final": [8.0, 1.0],
        "Ti_final": [7.0, 1.0],
    }

    report = c2c._build_external_reference_report(
        c2c._compare_results(scpn, None),
        c2c.ITER_SCENARIO,
        requested_torax=False,
    )

    assert report["schema_version"] == c2c.REPORT_SCHEMA_VERSION
    assert report["external_reference"]["admitted"] is False
    assert report["external_reference"]["status"] == "not_requested"
    assert report["external_reference"]["blocked_reasons"] == ["torax_not_requested"]
    assert c2c._verify_payload_digest(report) is True


def test_declared_torax_profiles_do_not_admit_unmatched_physics() -> None:
    """Declared torax profiles do not admit unmatched physics."""
    scpn = {
        "code": "scpn-control",
        "scenario": c2c.ITER_SCENARIO["name"],
        "rho": [0.0, 0.5, 1.0],
        "Te_final": [8.0, 5.0, 1.0],
        "Ti_final": [7.0, 4.0, 1.0],
    }
    torax = {
        "code": "torax",
        "scenario": c2c.ITER_SCENARIO["name"],
        "status": "done",
        "rho": [0.0, 0.5, 1.0],
        "Te_final": [7.9, 5.1, 1.1],
        "Ti_final": [7.1, 4.1, 1.0],
        "tau_E_s": 1.1,
    }

    report = c2c._build_external_reference_report(
        c2c._compare_results(scpn, torax),
        c2c.ITER_SCENARIO,
        requested_torax=True,
    )

    assert report["external_reference"]["admitted"] is False
    assert report["external_reference"]["status"] == "blocked"
    assert report["external_reference"]["diagnostic_comparison_available"] is True
    assert report["external_reference"]["blocked_reasons"] == [
        "transport_closures_not_matched",
        "current_geometry_not_matched",
        "source_channels_not_matched",
    ]
    assert report["external_reference"]["provider"] == "TORAX"
    assert report["scenario_sha256"] == c2c._sha256_payload(c2c.ITER_SCENARIO)
    assert c2c._verify_payload_digest(report) is True


def test_external_reference_report_rejects_digest_tampering() -> None:
    """External reference report rejects digest tampering."""
    scpn = {
        "code": "scpn-control",
        "scenario": c2c.ITER_SCENARIO["name"],
        "rho": [0.0, 1.0],
        "Te_final": [8.0, 1.0],
        "Ti_final": [7.0, 1.0],
    }
    report = c2c._build_external_reference_report(
        c2c._compare_results(scpn, None),
        c2c.ITER_SCENARIO,
        requested_torax=True,
    )
    report["benchmark"]["scpn_control"]["Te_final"][0] = 12.0

    assert c2c._verify_payload_digest(report) is False
