#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — faults that the Lean proof gate has to refuse.

# A gate that passes everything looks like one that finds nothing. This script plants one fault at a time in a copy of the proofs and asks
# the gate to refuse each for its own reason. The copy without a fault has to pass.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_DIR="$(mktemp -d)"
trap 'rm -rf -- "$WORK_DIR"' EXIT

# usage: planted NAME FILE LINES REASON
planted() {
    local copy="$WORK_DIR/$1"
    mkdir -p "$copy/tools"
    cp "$ROOT_DIR/tools/check_lean_proofs.sh" "$copy/tools/"
    cp -R "$ROOT_DIR/lean" "$ROOT_DIR/lakefile.lean" "$ROOT_DIR/lake-manifest.json" \
        "$ROOT_DIR/lean-toolchain" "$copy/"
    if [ -d "$ROOT_DIR/.lake" ]; then cp -R "$ROOT_DIR/.lake" "$copy/"; fi
    printf '%s\n' "$3" >>"$copy/lean/$2"
    if bash "$copy/tools/check_lean_proofs.sh" >"$copy/log" 2>&1; then
        if [ -n "$4" ]; then
            printf 'The Lean proof gate passed a planted fault: %s.\n' "$1" >&2
            exit 1
        fi
    elif [ -z "$4" ] || ! grep -q -F "$4" "$copy/log"; then
        printf 'The Lean proof gate gave another answer than expected: %s.\n' "$1" >&2
        cat "$copy/log" >&2
        exit 1
    fi
    printf 'as expected: %s\n' "$1"
}

planted 'no fault' SCPNControl/PulsedFSM.lean '' ''
planted 'warning in a module' SCPNControl/PulsedFSM.lean \
    'theorem planted (unused : Nat) : 1 = 1 := rfl' 'is not explicitly referenced'
planted 'warning in a test' test/AxiomsTest.lean \
    'theorem planted (unused : Nat) : 1 = 1 := rfl' 'is not explicitly referenced'
planted 'placeholder' SCPNControl/PulsedFSM.lean \
    'theorem planted : 1 = 2 := sorry' 'rejected proof placeholders'
planted 'proof by compiled code' SCPNControl/PulsedFSM.lean \
    'theorem planted : 10 < 20 := by native_decide' 'rests on'
planted 'module without an import' SCPNControl/Apart.lean \
    'theorem planted : 1 = 1 := rfl' 'does not import'
