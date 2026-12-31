# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — numbers that JSON does not have.
"""Say ``null`` where a report has no number.

``json.dumps`` writes ``NaN`` and ``Infinity``, which are not JSON; a parser in
another language refuses the whole document for one of them. Digests, evidence
and certificates refuse such a number (``allow_nan=False``). A report, the output
of a command and a line written inside a running loop state ``null`` instead: an
unbounded growth time is a result, and a loop must not stop for its log.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

__all__ = ["finite_or_null"]


def finite_or_null(value: object) -> object:
    """Return ``value`` with ``None`` in place of each NaN and infinity.

    Parameters
    ----------
    value : object
        A value for ``json.dumps``: mappings, lists and tuples are searched at
        every depth, anything else but a float is returned as it is.

    Returns
    -------
    object
        New mappings and lists with the same content and finite numbers only.
    """
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {key: finite_or_null(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [finite_or_null(item) for item in value]
    return value
