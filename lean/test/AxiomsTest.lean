/-
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SCPN Control — axioms behind the Lean proofs.
-/

import SCPNControl
import Lean.Elab.Command

set_option autoImplicit false

open Lean Elab Command

/-- Refuse the package if a declaration of it, a private one too, rests on more
than the three axioms of Lean's own library. A placeholder rests on others, and so
does a proof by `native_decide`. -/
elab "#check_axioms_of_package" : command => do
  let env ← getEnv
  let allowed := [``propext, ``Classical.choice, ``Quot.sound]
  let mut proofs := 0
  for (module, data) in env.header.moduleNames.zip env.header.moduleData do
    unless (`SCPNControl).isPrefixOf module do
      continue
    for (name, info) in data.constNames.zip data.constants do
      if info.isAxiom then
        throwError "{module} assumes {name} without a proof"
      for used in ← collectAxioms name do
        unless allowed.contains used do
          throwError "{name} of {module} rests on {used}"
      if info.isTheorem then
        proofs := proofs + 1
  if proofs == 0 then
    throwError "no proof was found, so nothing was checked"

#check_axioms_of_package
