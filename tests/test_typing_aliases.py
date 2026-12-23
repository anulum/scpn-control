# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Shared typing alias tests

"""Contract tests for the shared numpy typing aliases."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

import scpn_control._typing as _typing


@pytest.mark.parametrize(
    ("alias", "specialisation"),
    [
        pytest.param(_typing.FloatArray, npt.NDArray[np.float64], id="FloatArray"),
        pytest.param(_typing.AnyFloatArray, npt.NDArray[np.floating[Any]], id="AnyFloatArray"),
        pytest.param(_typing.AnyComplexArray, npt.NDArray[np.complexfloating[Any, Any]], id="AnyComplexArray"),
        pytest.param(_typing.BoolArray, npt.NDArray[np.bool_], id="BoolArray"),
        pytest.param(_typing.IndexArray, npt.NDArray[np.int_], id="IndexArray"),
    ],
)
def test_alias_is_its_documented_specialisation(alias: object, specialisation: object) -> None:
    """Outputs are float64, inputs any precision, masks boolean and indices platform integers."""
    assert alias == specialisation


def test_aliases_are_distinct() -> None:
    """No two aliases describe the same array type at a module boundary."""
    aliases: list[object] = [getattr(_typing, name) for name in _typing.__all__]
    assert all(first != second for first, second in itertools.combinations(aliases, 2))


def test_all_exports_sorted_and_complete() -> None:
    """``__all__`` lists every alias in sorted order."""
    assert _typing.__all__ == ["AnyComplexArray", "AnyFloatArray", "BoolArray", "FloatArray", "IndexArray"]
    assert _typing.__all__ == sorted(_typing.__all__)


def test_float64_array_is_a_runtime_instance_of_ndarray() -> None:
    """A constructed float64 array is a concrete ndarray the alias describes."""
    array = np.zeros(3, dtype=np.float64)
    assert isinstance(array, np.ndarray)
    assert array.dtype == np.float64
