#implementation

> `PropertyCheck` is the shared record of what a report actually checked, with a status
> (`:verified`, `:violated`, `:unknown` or `:inapplicable`), the method and tolerance applied,
> the evidence read, its assumptions and a reason. Feature Q63.

> Sources: [[LP-127 Production readiness and compositional learning]] #4; code: `lib/LenticulumCore.jl/src/checks.jl`, `lib/Mycelium.jl/src/passing.jl`, `lib/VariationalDiffusion.jl/src/report.jl`; tests: `lib/LenticulumCore.jl/test/checks.jl`, `lib/Mycelium.jl/test/report_checks.jl`, `lib/VariationalDiffusion.jl/test/q63_report_checks.jl`
>
> Theory (CT-ML wiki): —

## 1. Status model

A flag list cannot distinguish a property that passed from one that was never checked (missing
reference, unset threshold, matrix-free solver without a condition estimate, or an iterated
schedule that stopped at a fixed point without certifying exact marginals). Each property is
instead recorded as a `PropertyCheck` with one of four statuses:

| status | meaning |
|---|---|
| `:verified` | the check ran and passed under the recorded `method`, `tolerance`, `evidence` and `assumptions` |
| `:violated` | the check ran and observed a failure or threshold breach |
| `:unknown` | the check could not decide (missing reference, unset threshold, unavailable estimator, too few starts, nonfinite residual, or uncertified exactness) |
| `:inapplicable` | the property does not apply to this query/graph or was not required by the caller (e.g. `:unique` when `require_unique = false`, `:lowest_energy` on a relation without an energy, `:round_trip` without hard clamps) |

A property with no recorded check has `property_status(r, prop) === :unknown`.

## 2. Type layout and AD safety

`PropertyCheck` is non-parametric and every field is concrete (`Symbol`, `String`, and the
three-member concrete union `Union{Nothing,Float64,NamedTuple{(:atol, :rtol),Tuple{Float64,Float64}}}`
for `tolerance`), so `Vector{PropertyCheck}` has concrete element type and adds no entry to
`tools/type_audit_exceptions.toml`. Real tolerances are converted through `stop_gradient` to
primal `Float64` so dual numbers under ForwardDiff never throw or leak into diagnostic reports.

Equality (`==`) compares `tolerance` with `isequal`, matching `hash` so `NaN` tolerances hash and
compare consistently in sets and dictionaries.

## 3. Query helpers

- `property_checks(r)` returns the report's checks (`ConvergenceReport`, `QueryReport`, or a
  `Vector{PropertyCheck}` directly).
- `property_check(r, prop)` returns the first `PropertyCheck` for `prop`, or `nothing`.
- `property_status(r, prop)` returns its status, or `:unknown` if absent. When a report contains
  multiple checks for `prop`, statuses combine conservatively (`:violated` > `:unknown` >
  `:verified` > `:inapplicable`) so a later violation cannot be hidden by an earlier pass.
- `properties_with_status(r, status)` lists the recorded properties with `status` (validating
  `status`).
- `has_violations(r)` reports whether any recorded check is `:violated`.
- `all_verified(r)` requires at least one `:verified` check and no `:violated` or `:unknown`
  check (`:inapplicable` checks are allowed).
- `all_verified(r, props; allow_inapplicable = false)` checks a non-empty set of requested
  property `Symbol`s (empty `props` returns `false`; non-`Symbol` elements throw
  `ArgumentError`); any missing property evaluates to `:unknown` and returns `false`.
