#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Lean proof gate.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if grep -R -n -E '\b(sorry|admit|axiom|unsafe)\b' -- lakefile.lean lean; then
    printf 'Lean proof gate rejected proof placeholders or unsafe declarations.\n' >&2
    exit 1
fi

if grep -R -n -E 'set_option[[:space:]]+linter\.[A-Za-z0-9_.-]+[[:space:]]+false' -- lakefile.lean lean; then
    printf 'Lean proof gate rejected disabled linter options in proof sources.\n' >&2
    exit 1
fi

# The build and the check of the axioms reach a module only through the entry point.
for module in lean/SCPNControl/*.lean; do
    name="$(basename "$module" .lean)"
    if ! grep -q -x "import SCPNControl.$name" lean/SCPNControl.lean; then
        printf 'Lean proof gate: SCPNControl.lean does not import %s.\n' "$module" >&2
        exit 1
    fi
done

lake build --wfail SCPNControl
for source in lean/SCPNControl/*.lean lean/SCPNControl.lean lean/test/*.lean; do
    lake env lean -DwarningAsError=true "$source"
done
