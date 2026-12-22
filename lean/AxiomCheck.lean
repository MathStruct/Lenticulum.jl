import Lenticulum

/-!
Fails when a theorem of the library uses an axiom beyond Lean's own three. `sorry` is one: it compiles
with a warning only, through the axiom `sorryAx`.
-/

open Lean

run_cmd do
  let env ← getEnv
  let allowed := [``propext, ``Classical.choice, ``Quot.sound]
  let mut checked := 0
  for (name, info) in env.constants.map₁ do
    let some idx := env.getModuleIdxFor? name | continue
    unless (`Lenticulum).isPrefixOf env.header.moduleNames[idx.toNat]! do continue
    unless info matches .thmInfo _ do continue
    checked := checked + 1
    let bad := (← Elab.Command.liftCoreM (collectAxioms name)).filter (· ∉ allowed)
    unless bad.isEmpty do throwError "{name} uses {bad}"
  if checked = 0 then throwError "no theorem found"
  logInfo m!"{checked} theorems checked"
