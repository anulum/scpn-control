#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Mutation test runner for the volt-second numeric core.
#
# mutmut 2.5 splits its --runner option on whitespace and runs it without a
# shell, so each target's test command lives in a script of its own.
# tools/audit_mutation_survivors.py sets VENV_PY to its own interpreter; a direct
# call falls back to the python on PATH. See docs/mutation_testing.md.
set -euo pipefail
cd "$(dirname "$0")/../.."
VENV_PY="${VENV_PY:-$(command -v python)}"
exec "$VENV_PY" -m pytest -x -q -p no:cacheprovider tests/test_volt_second_manager.py tests/test_volt_second_core_numeric.py tests/test_volt_second_profiles_numeric.py tests/test_volt_second_core_contract.py
