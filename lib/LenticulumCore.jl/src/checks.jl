# ---------------------------------------------------------------------------
# What a report checked (Q63): one record per property, with its status, the method and
# tolerance of the check, the evidence it read, its assumptions and the reason for the status.
#
# Shared by the graph report (Mycelium's `ConvergenceReport`) and the query report
# (VariationalDiffusion's `QueryReport`). A property nobody checked stays `:unknown`; the
# queries below never turn a missing check into `:verified`. See `checks.md`.
# ---------------------------------------------------------------------------

const _CHECK_STATUSES = (:verified, :violated, :unknown, :inapplicable)

# Concrete members only (three, which the compiler splits), so a `PropertyCheck` field needs no
# type-audit exception (Q2).
const _CheckTolerance = Union{Nothing,Float64,NamedTuple{(:atol, :rtol),Tuple{Float64,Float64}}}

# A tolerance is a diagnostic, not a value to differentiate: the primal value of a dual number.
_normalize_check_tolerance(::Nothing) = nothing
_normalize_check_tolerance(x::Real) = Float64(stop_gradient(x))
_normalize_check_tolerance(t::NamedTuple{(:atol, :rtol),<:Tuple{Real,Real}}) =
    (atol = Float64(stop_gradient(t.atol)), rtol = Float64(stop_gradient(t.rtol)))
_normalize_check_tolerance(t) = throw(ArgumentError(
    "a PropertyCheck tolerance is nothing, a real number or (atol = …, rtol = …) of real numbers; got $(typeof(t))"))

"""
    PropertyCheck(property, status, method, tolerance, evidence, assumptions, reason)
    PropertyCheck(property, status; method = :none, tolerance = nothing, evidence = :none,
                  assumptions = "", reason = "")

One property of a result and what a report knows about it (Q63). Fields:

| field | meaning |
|---|---|
| `property` | the property, a `Symbol` (`:converged`, `:fixed_point`, `:exact_marginals`, …) |
| `status` | `:verified`, `:violated`, `:unknown` (not checked, or the check could not decide) or `:inapplicable` (the property does not apply to this result or was not asked for) |
| `method` | how it was checked, a `Symbol`; `:none` when nothing was run |
| `tolerance` | the bound the check used: `nothing`, a `Float64`, or `(atol = …, rtol = …)` |
| `evidence` | what the check read, a `Symbol` (`:solver_residual`, `:graph_structure`, …); `:none` when nothing |
| `assumptions` | what the status rests on besides the evidence, a `String` |
| `reason` | why this status, a `String` |

`status` must be one of the four symbols; anything else throws an `ArgumentError`. A real
`tolerance` is stored as its primal `Float64` value (dual numbers are stripped with
[`stop_gradient`](@ref)); other types throw an `ArgumentError`.

Read a report's checks with [`property_checks`](@ref), [`property_check`](@ref),
[`property_status`](@ref), [`all_verified`](@ref), [`has_violations`](@ref) and
[`properties_with_status`](@ref). A property that has no check is `:unknown`.
"""
struct PropertyCheck
    property::Symbol
    status::Symbol
    method::Symbol
    tolerance::_CheckTolerance
    evidence::Symbol
    assumptions::String
    reason::String
    function PropertyCheck(property::Symbol, status::Symbol, method::Symbol, tolerance,
                           evidence::Symbol, assumptions::AbstractString, reason::AbstractString)
        status in _CHECK_STATUSES || throw(ArgumentError(
            "PropertyCheck status must be one of $(_CHECK_STATUSES); got :$status"))
        return new(property, status, method, _normalize_check_tolerance(tolerance),
                   evidence, String(assumptions), String(reason))
    end
end

PropertyCheck(property::Symbol, status::Symbol; method::Symbol = :none, tolerance = nothing,
              evidence::Symbol = :none, assumptions::AbstractString = "", reason::AbstractString = "") =
    PropertyCheck(property, status, method, tolerance, evidence, assumptions, reason)

Base.:(==)(a::PropertyCheck, b::PropertyCheck) =
    a.property === b.property && a.status === b.status && a.method === b.method &&
    isequal(a.tolerance, b.tolerance) && a.evidence === b.evidence &&
    a.assumptions == b.assumptions && a.reason == b.reason
Base.hash(c::PropertyCheck, h::UInt) =
    hash(c.reason, hash(c.assumptions, hash(c.evidence, hash(c.tolerance, hash(c.method,
        hash(c.status, hash(c.property, hash(:PropertyCheck, h))))))))

_show_tolerance(io::IO, ::Nothing) = print(io, "nothing")
_show_tolerance(io::IO, t::Float64) = print(io, t)
_show_tolerance(io::IO, t::NamedTuple) = print(io, "(atol = ", t.atol, ", rtol = ", t.rtol, ")")

Base.show(io::IO, c::PropertyCheck) = (print(io, "PropertyCheck(:", c.property, ", :", c.status, "; method = :", c.method,
    ", tolerance = "); _show_tolerance(io, c.tolerance); print(io, ", evidence = :", c.evidence, ")"))

# One line per check in a report's text/plain display (Mycelium, VariationalDiffusion).
function _show_check_line(io::IO, c::PropertyCheck; indent::AbstractString = "  ")
    print(io, indent, c.property, ": ", c.status, " (", c.method)
    c.tolerance === nothing || (print(io, ", tol = "); _show_tolerance(io, c.tolerance))
    print(io, ", evidence ", c.evidence, ")")
    isempty(c.reason) || print(io, ": ", c.reason)
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", c::PropertyCheck)
    print(io, "PropertyCheck ")
    _show_check_line(io, c; indent = "")
    isempty(c.assumptions) || print(io, "\n  assumptions: ", c.assumptions)
    return nothing
end

"""
    property_checks(r) -> AbstractVector{PropertyCheck}

The checks a report `r` carries, in the order they were made. Defined for a vector of
[`PropertyCheck`](@ref)s (itself) and extended by the reports that record checks: Mycelium's
`ConvergenceReport` and VariationalDiffusion's `QueryReport`.
"""
property_checks(cs::AbstractVector{PropertyCheck}) = cs

"""
    property_check(r, prop::Symbol) -> Union{Nothing,PropertyCheck}

The first check of property `prop` in [`property_checks`](@ref)`(r)`, or `nothing` when `r`
has none.
"""
function property_check(r, prop::Symbol)
    for c in property_checks(r)
        c.property === prop && return c
    end
    return nothing
end

"""
    property_status(r, prop::Symbol) -> Symbol

The status of property `prop` in `r`: `:verified`, `:violated`, `:unknown` or `:inapplicable`.
A property that `r` has no check for is `:unknown`: a missing check is never taken for a passed
one. If `r` carries several checks for `prop`, the status combines them conservatively in the
precedence `:violated` > `:unknown` > `:verified` > `:inapplicable`, so a later violation or
unchecked entry cannot be hidden by an earlier pass.
"""
function property_status(r, prop::Symbol)
    found = false
    status = :inapplicable
    for c in property_checks(r)
        c.property === prop || continue
        found = true
        st = c.status
        st === :violated && return :violated
        if st === :unknown
            status = :unknown
        elseif st === :verified && status === :inapplicable
            status = :verified
        end
    end
    return found ? status : :unknown
end

"""
    properties_with_status(r, status::Symbol) -> Vector{Symbol}

The properties whose check in `r` has `status`, in the order of the checks. `status` must be
`:verified`, `:violated`, `:unknown` or `:inapplicable`; anything else throws an
`ArgumentError`. Properties `r` has no check for are not listed, under `:unknown` either.
"""
function properties_with_status(r, status::Symbol)
    status in _CHECK_STATUSES || throw(ArgumentError(
        "status must be one of $(_CHECK_STATUSES); got :$status"))
    return Symbol[c.property for c in property_checks(r) if c.status === status]
end

"""
    has_violations(r) -> Bool

Whether some check in `r` is `:violated`. `false` does not mean that everything holds: checks
can be `:unknown`. Use [`all_verified`](@ref) for that.
"""
has_violations(r) = any(c -> c.status === :violated, property_checks(r))

"""
    all_verified(r) -> Bool
    all_verified(r, props; allow_inapplicable = false) -> Bool

Without `props`: whether every check in `r` is `:verified` or `:inapplicable`, and at least one
is `:verified`. A report without checks, or with only inapplicable ones, is not verified; one
`:unknown` or `:violated` check makes it `false`.

With `props` (a `Symbol`, or a non-empty collection of `Symbol`s): whether every property in
`props` has [`property_status`](@ref) equal to `:verified`, or `:inapplicable` when
`allow_inapplicable = true`. An empty `props` returns `false` (nothing requested, nothing
verified), a non-`Symbol` element throws an `ArgumentError`, and a property `r` has no check for
is `:unknown` and returns `false`. Duplicate checks for the same property are combined
conservatively by [`property_status`](@ref), so a violation cannot be hidden by an earlier pass.
"""
function all_verified(r)
    cs = property_checks(r)
    isempty(cs) && return false
    anyverified = false
    for c in cs
        st = c.status
        if st === :verified
            anyverified = true
        elseif st !== :inapplicable
            return false
        end
    end
    return anyverified
end

function all_verified(r, props; allow_inapplicable::Bool = false)
    any_prop = false
    ok = true
    for p in props
        p isa Symbol || throw(ArgumentError("expected property names to be Symbols; got $(typeof(p))"))
        any_prop = true
        if ok
            st = property_status(r, p)
            ok = st === :verified || (allow_inapplicable && st === :inapplicable)
        end
    end
    return any_prop && ok
end
all_verified(r, prop::Symbol; allow_inapplicable::Bool = false) = all_verified(r, (prop,); allow_inapplicable)
