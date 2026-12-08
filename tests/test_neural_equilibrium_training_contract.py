# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Neural-Equilibrium Training and Claim Contract Tests
"""Input contracts of GEQDSK training and the reference re-check of claim evidence.

GEQDSK training refuses an equilibrium whose boundary flux equals its axis
flux, and refuses fewer than three samples, which its train, validation and
test split needs. Claim evidence re-checks the reference source itself, so a
relaxed reference validator cannot admit an inadmissible source.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
from pathlib import Path
from typing import Any

import pytest

import validation.validate_neural_equilibrium_reference as reference_validation
from scpn_control.core.eqdsk import read_geqdsk, write_geqdsk
from scpn_control.core.neural_equilibrium import (
    NeuralEqConfig,
    NeuralEquilibriumAccelerator,
    neural_equilibrium_claim_evidence,
)

_SPARC_GEQDSK = Path(__file__).resolve().parents[1] / "validation" / "reference_data" / "sparc" / "lmode_vv.geqdsk"


def _accelerator() -> NeuralEquilibriumAccelerator:
    """Return a small accelerator for GEQDSK training."""
    return NeuralEquilibriumAccelerator(NeuralEqConfig(n_components=2, hidden_sizes=(8,)))


@pytest.mark.parametrize(("n_perturbations", "n_samples"), [(0, 1), (1, 2)], ids=["one", "two"])
def test_training_refuses_fewer_than_three_samples(n_perturbations: int, n_samples: int) -> None:
    """One file with fewer than two perturbations cannot fill the three-way split."""
    message = (
        "GEQDSK training needs at least 3 samples (files × (1 + n_perturbations)) "
        f"for its train, validation and test sets; got {n_samples}."
    )

    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        _accelerator().train_from_geqdsk([_SPARC_GEQDSK], n_perturbations=n_perturbations, seed=0)


def test_training_with_three_samples_uses_a_validation_sample() -> None:
    """The smallest admitted training set has a validation sample and a finite validation loss."""
    result = _accelerator().train_from_geqdsk([_SPARC_GEQDSK], n_perturbations=2, seed=0)

    assert result.n_samples == 3
    assert math.isfinite(result.val_loss)


@pytest.mark.parametrize("n_perturbations", [0, 3], ids=["unperturbed", "perturbed"])
def test_training_refuses_an_equilibrium_with_equal_axis_and_boundary_flux(
    tmp_path: Path, n_perturbations: int
) -> None:
    """Normalised flux is undefined when the boundary flux equals the axis flux."""
    source = read_geqdsk(_SPARC_GEQDSK)
    degenerate_path = tmp_path / "degenerate.geqdsk"
    write_geqdsk(dataclasses.replace(source, sibry=source.simag), degenerate_path)
    message = f"{degenerate_path}: the boundary flux equals the axis flux; the normalised flux is undefined."

    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        _accelerator().train_from_geqdsk([_SPARC_GEQDSK, degenerate_path], n_perturbations=n_perturbations, seed=0)


def test_claim_evidence_rechecks_the_reference_source_after_a_passing_validator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A validator that passes an inadmissible source still yields no claim evidence."""
    accel = NeuralEquilibriumAccelerator(
        NeuralEqConfig(n_components=6, hidden_sizes=(), n_input_features=12, grid_shape=(17, 19))
    )
    weights = tmp_path / "weights.npz"
    pretraining = accel.pretrain_from_synthetic_equilibria(160, seed=3, save_path=weights)
    artifact = tmp_path / "reference.json"
    artifact.write_text(json.dumps({"source": "synthetic_regression_reference"}), encoding="utf-8")
    calls: list[tuple[Path, bool]] = []

    def passing_validator(path: Path, *, require_reference_artifacts: bool) -> dict[str, Any]:
        """Pass every artefact, as a relaxed validator would."""
        calls.append((path, require_reference_artifacts))
        return {"status": "pass"}

    monkeypatch.setattr(reference_validation, "validate_neural_equilibrium_reference", passing_validator)

    with pytest.raises(ValueError, match=r"^neural-equilibrium reference source is not admissible$"):
        neural_equilibrium_claim_evidence(
            pretraining,
            weights_path=weights,
            source="documented_public_reference",
            source_id="id",
            reference_artifact_path=artifact,
        )

    assert calls == [(artifact, True)]
