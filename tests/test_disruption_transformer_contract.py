# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Disruption Transformer and Checkpoint-Inference Contract Tests
"""Contracts of the disruption transformer and of checkpoint inference.

The transformer refuses to run without torch and refuses inputs that are not
one single-feature sequence. Checkpoint inference accepts a model without MC
dropout, and a failing model either raises or, with both legacy opt-ins,
falls back to the heuristic risk with the failure recorded.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pytest
import torch

from scpn_control.control import disruption_predictor
from scpn_control.control.disruption_predictor import DisruptionTransformer, predict_disruption_risk_safe

_TORCH_REQUIRED = "^Torch is required for DisruptionTransformer\\.$"


def test_transformer_construction_requires_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without torch the transformer cannot be built."""
    monkeypatch.setattr(disruption_predictor, "torch", None)

    with pytest.raises(RuntimeError, match=_TORCH_REQUIRED):
        DisruptionTransformer(seq_len=8)


def test_transformer_inference_requires_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    """A built transformer refuses both inference entry points once torch is gone."""
    model = DisruptionTransformer(seq_len=8)
    batch = torch.zeros(1, 8, 1)
    monkeypatch.setattr(disruption_predictor, "torch", None)

    with pytest.raises(RuntimeError, match=_TORCH_REQUIRED):
        model.predict_with_uncertainty(batch, n_samples=2)
    with pytest.raises(RuntimeError, match=_TORCH_REQUIRED):
        model.predict(np.zeros(8))


@pytest.mark.parametrize(
    ("sequence", "message"),
    [
        (np.zeros((8, 2)), "Input feature dimension must be 1; got 2."),
        (np.zeros((1, 1, 8, 1)), "Input sequence must have rank 1, 2, or 3; got rank 4."),
        (np.zeros((2, 8, 1)), "predict expects exactly one sequence."),
    ],
    ids=["two-features", "rank-four", "two-sequences"],
)
def test_transformer_predict_refuses_a_malformed_sequence(sequence: Any, message: str) -> None:
    """``predict`` takes exactly one single-feature sequence of rank 1, 2 or 3."""
    model = DisruptionTransformer(seq_len=8)

    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        model.predict(sequence)


class _FailingModel:
    """A loaded model whose inference fails."""

    def eval(self) -> None:
        """Accept the switch to evaluation mode."""

    def __call__(self, batch: torch.Tensor) -> torch.Tensor:
        """Fail as a broken checkpoint would."""
        raise RuntimeError("corrupt weights")


def _serve_model(monkeypatch: pytest.MonkeyPatch, model: object) -> None:
    """Make checkpoint loading return ``model`` with an eight-sample window."""

    def load(**_kwargs: Any) -> tuple[object, dict[str, Any]]:
        """Return the given model and its checkpoint metadata."""
        return model, {"seq_len": 8, "weights_sha256": "0" * 64}

    monkeypatch.setattr(disruption_predictor, "load_or_train_predictor", load)


def test_checkpoint_inference_accepts_a_model_without_mc_dropout(monkeypatch: pytest.MonkeyPatch) -> None:
    """A model without ``predict_with_uncertainty`` gives its deterministic risk as the centre."""
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(8, 1), torch.nn.Sigmoid())
    _serve_model(monkeypatch, model)
    signal = np.linspace(0.0, 1.0, 12)
    with torch.no_grad():
        expected = float(model(torch.tensor(signal[:8], dtype=torch.float32).reshape(1, -1, 1)).item())

    risk, meta = predict_disruption_risk_safe(signal)

    assert risk == pytest.approx(expected)
    assert meta["mode"] == "checkpoint"
    assert meta["risk_center"] == pytest.approx(expected)
    assert meta["risk_samples_used"] == len(disruption_predictor.PROBABILISTIC_SIGMA_LEVELS) + 1
    assert meta["probabilistic_method"] == "transformer_mc_plus_sigma_points"
    assert meta["model_risk_mean"] == pytest.approx(expected)
    assert meta["model_risk_std"] == 0.0


class _McDropoutModel:
    """A loaded model that reports an MC-dropout mean and spread."""

    def predict_with_uncertainty(self, batch: torch.Tensor, n_samples: int) -> tuple[float, float]:
        """Return a fixed mean and spread for any batch."""
        return 0.3, 0.05


def test_checkpoint_metadata_keeps_the_model_spread_apart_from_the_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    """The model's MC-dropout mean and spread survive beside the combined sigma-point summary."""
    _serve_model(monkeypatch, _McDropoutModel())
    signal = np.linspace(0.0, 1.0, 12)

    risk, meta = predict_disruption_risk_safe(signal)

    combined = np.clip(
        np.append(
            disruption_predictor._deterministic_risk_samples(signal, None),
            [0.3],
        ),
        0.0,
        1.0,
    )
    assert risk == pytest.approx(0.3)
    assert meta["model_risk_mean"] == pytest.approx(0.3)
    assert meta["model_risk_std"] == pytest.approx(0.05)
    assert meta["risk_mean"] == pytest.approx(float(np.mean(combined)))
    assert meta["risk_std"] == pytest.approx(float(np.std(combined)))


def test_checkpoint_inference_failure_raises_without_the_legacy_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failing model raises when inference fallback is not enabled."""
    _serve_model(monkeypatch, _FailingModel())

    with pytest.raises(
        RuntimeError, match="^Transformer inference failed and legacy inference fallback is disabled"
    ) as info:
        predict_disruption_risk_safe(np.linspace(0.0, 1.0, 12))

    assert isinstance(info.value.__cause__, RuntimeError)


def test_checkpoint_inference_failure_falls_back_with_both_opt_ins(monkeypatch: pytest.MonkeyPatch) -> None:
    """With both legacy opt-ins a failing model falls back to the heuristic risk and records why."""
    _serve_model(monkeypatch, _FailingModel())
    signal = np.linspace(0.0, 1.0, 12)
    heuristic = float(np.clip(disruption_predictor.predict_disruption_risk(signal, None), 0.0, 1.0))

    risk, meta = predict_disruption_risk_safe(
        signal, allow_inference_fallback=True, allow_legacy_inference_fallback=True
    )

    assert risk == pytest.approx(heuristic)
    assert meta["mode"] == "fallback"
    assert meta["reason"] == "inference_failed:RuntimeError"
    assert meta["probabilistic_method"] == "deterministic_sigma_points"
