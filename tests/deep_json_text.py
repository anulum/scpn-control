# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — a JSON text that no reader takes.
"""A list inside a list, deeper than any supported Python reads it.

Up to 3.13 the reader of JSON counts to about 10 000 levels. Since 3.14 it goes as deep
as the stack allows: 65 000 levels with the 8 MiB of a usual system and 131 000 with the
16 MiB of a hosted runner. A text of 20 000 levels was therefore no error there.
"""

from __future__ import annotations

LEVELS = 500_000
DEEP_JSON = b"[" * LEVELS + b"0" + b"]" * LEVELS
"""One million bytes, below the one MiB that the reader of package metadata takes."""
